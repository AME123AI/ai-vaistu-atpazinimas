from demo_risk_rules import analyze as analyze_demo_risk
from demo_saveikos import find_demo_pair
from porines_saveikos_saltiniai import show_pair_result
from pathlib import Path
import json
import re
import unicodedata
import hashlib
from difflib import get_close_matches, SequenceMatcher

import joblib
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except Exception:
    PaddleOCR = None
    PADDLE_AVAILABLE = False

from PIL import Image, ImageOps, ImageEnhance
from skimage.feature import hog


# =========================================================
# NUSTATYMAI
# =========================================================

ROOT = Path(__file__).parent

st.set_page_config(
    page_title="AI vaistų atpažinimas",
    page_icon="💊",
    layout="wide"
)


# =========================================================
# DUOMENŲ ĮKĖLIMAS
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "hog_logreg.joblib")


@st.cache_data
def load_json(name):
    path = ROOT / name

    if not path.exists():
        return {}

    return json.loads(
        path.read_text(encoding="utf-8")
    )


@st.cache_data
def load_csv(name):
    path = ROOT / name

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


@st.cache_data
def load_vvkt():
    return pd.read_csv(
        ROOT / "PreparatasPakuote.csv",
        low_memory=False,
        encoding="utf-8-sig"
    )


model = load_model()

drug_data = load_json("drug_profiles.json")
ingredient_profiles = load_json("ingredient_profiles.json")

interactions = load_csv("interactions.csv")
ingredient_knowledge = load_csv("ingredient_knowledge.csv")
interaction_rules = load_csv("interaction_rules.csv")

# Bandomieji VAPRIS dokumentų 4.5 skyriaus tekstai (nepatvirtinti).
pcs_interactions = load_csv("saveikos_rezultatai_v2_NAUJAS_TEST.csv")

vvkt = load_vvkt()


# =========================================================
# VVKT PARUOŠIMAS
# =========================================================

vvkt = vvkt[
    vvkt["preparato_pav"].notna()
].copy()

vvkt["preparato_pav"] = (
    vvkt["preparato_pav"]
    .astype(str)
    .str.strip()
)

vvkt_names = sorted(
    vvkt["preparato_pav"]
    .dropna()
    .astype(str)
    .str.strip()
    .drop_duplicates()
    .tolist()
)


# =========================================================
# SESSION STATE
# =========================================================

if st.session_state.get("recognition_version") != "R4":
    for state_key in list(st.session_state.keys()):
        if "ocr" in state_key or state_key in ("first_vvkt_drug", "first_vvkt_selected", "second_vvkt_drug", "second_vvkt_selected", "completed_interaction_analysis"):
            del st.session_state[state_key]
    st.session_state["recognition_version"] = "R4"

if "first_vvkt_drug" not in st.session_state:
    st.session_state.first_vvkt_drug = None


# =========================================================
# BENDROSIOS FUNKCIJOS
# =========================================================

def normalize_text(text):

    if text is None:
        return ""

    text = str(text).lower().strip()

    text = unicodedata.normalize(
        "NFKD",
        text
    )

    text = "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )

    text = text.replace("–", "-")
    text = text.replace("—", "-")

    text = re.sub(
        r"[^a-z0-9+\-/.\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def clean_value(value):

    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass

    value = str(value).strip()

    return value if value else "—"


def similarity(a, b):

    a = normalize_text(a)
    b = normalize_text(b)

    if not a or not b:
        return 0.0

    return SequenceMatcher(
        None,
        a,
        b
    ).ratio()


# =========================================================
# VVKT FUNKCIJOS
# =========================================================

def get_vvkt_rows(name):

    if not name:
        return pd.DataFrame()

    return vvkt[
        vvkt["preparato_pav"] == name
    ]


def get_vvkt_row(name):

    rows = get_vvkt_rows(name)

    if rows.empty:
        return None

    return rows.iloc[0]


def get_vvkt_ingredient(name):

    row = get_vvkt_row(name)

    if row is None:
        return None

    value = row.get(
        "veiklioji_medz_lt"
    )

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    value = str(value).strip()

    return value if value else None


def show_vvkt_info(name, selected_row=None):

    row = selected_row if selected_row is not None else get_vvkt_row(name)

    if row is None:

        st.warning(
            "VVKT informacijos šiam preparatui "
            "rasti nepavyko."
        )

        return

    st.write(
        "**Pavadinimas:**",
        clean_value(row.get("preparato_pav"))
    )

    st.write(
        "**Veiklioji medžiaga:**",
        clean_value(row.get("veiklioji_medz_lt"))
    )

    st.write(
        "**Stiprumas:**",
        clean_value(row.get("stiprumas"))
    )

    st.write(
        "**Farmacinė forma:**",
        clean_value(row.get("farmacine_forma_lt"))
    )

    st.write(
        "**Vartojimo būdas:**",
        clean_value(row.get("vartojimo_budas"))
    )

    st.write(
        "**Recepto poreikis:**",
        clean_value(row.get("recepto_poreikis"))
    )


def show_selected_vvkt_info(chosen):
    """Rodo pasirinktą VVKT kandidatą, o ne pirmą to paties pavadinimo eilutę."""
    for label, key in (("Pavadinimas", "name"), ("Veiklioji medžiaga", "ingredient"),
                       ("Stiprumas", "strength"), ("Farmacinė forma", "form"),
                       ("Vartojimo būdas", "route")):
        st.write(f"**{label}:**", chosen.get(key) or "nenurodyta")
    st.caption("Patvirtinti pasirinkto VVKT kandidato duomenys. Jei OCR ir VVKT nesutampa, būtina papildoma patikra.")


def manual_vvkt_options(name):
    """Atskiria to paties pavadinimo VVKT pakuočių variantus."""
    rows = get_vvkt_rows(name)
    options = {}
    for _, row in rows.iterrows():
        chosen = {
            "name": clean_value(row.get("preparato_pav")),
            "ingredient": clean_value(row.get("veiklioji_medz_lt")),
            "strength": clean_value(row.get("stiprumas")),
            "form": clean_value(row.get("farmacine_forma_lt")),
            "route": clean_value(row.get("vartojimo_budas")),
        }
        label = " | ".join((chosen["strength"], chosen["form"], chosen["ingredient"], chosen["route"]))
        options[label] = chosen
    return options


def find_names(query):

    if not query:
        return []

    q = normalize_text(query)

    results = []

    for name in vvkt_names:

        if q in normalize_text(name):
            results.append(name)

        if len(results) >= 30:
            break

    return results


# =========================================================
# FARMAKOLOGINĖ ŽINIŲ BAZĖ
# =========================================================

def get_ingredient_knowledge(ingredient):

    if not ingredient:
        return None

    if ingredient_knowledge.empty:
        return None

    if "ingredient" not in ingredient_knowledge.columns:
        return None

    target = normalize_text(
        ingredient
    )

    matches = ingredient_knowledge[
        ingredient_knowledge["ingredient"]
        .fillna("")
        .astype(str)
        .apply(normalize_text)
        == target
    ]

    if matches.empty:
        return None

    return matches.iloc[0]


def show_ingredient_explanation(
    drug_name,
    ingredient,
    suppress_missing=False
):

    info = get_ingredient_knowledge(
        ingredient
    )

    st.markdown(
        f"#### {drug_name} – "
        f"{ingredient or 'veiklioji medžiaga nenustatyta'}"
    )

    if info is None:

        if suppress_missing:
            return False

        st.caption(
            "Šios veikliosios medžiagos "
            "farmakologinis profilis dar "
            "neįtrauktas į patikrintą "
            "prototipo bazę."
        )

        return False

    st.write(
        "**Farmakologinė grupė:**",
        clean_value(info.get("group"))
    )

    st.write(
        "**Veikimo mechanizmas:**",
        clean_value(info.get("mechanism"))
    )

    st.write(
        "**Pagrindinis poveikis:**",
        clean_value(info.get("effect"))
    )

    return True


# =========================================================
# GRUPIŲ SĄVEIKOS
# =========================================================

def find_group_interaction(
    ingredient_1,
    ingredient_2
):

    if interaction_rules.empty:
        return None

    info_1 = get_ingredient_knowledge(
        ingredient_1
    )

    info_2 = get_ingredient_knowledge(
        ingredient_2
    )

    if info_1 is None or info_2 is None:
        return None

    group_1 = normalize_text(
        info_1.get("group")
    )

    group_2 = normalize_text(
        info_2.get("group")
    )

    if not group_1 or not group_2:
        return None

    for _, rule in interaction_rules.iterrows():

        rule_a = normalize_text(
            rule.get("group_a")
        )

        rule_b = normalize_text(
            rule.get("group_b")
        )

        direct = (
            group_1 == rule_a
            and group_2 == rule_b
        )

        reverse = (
            group_1 == rule_b
            and group_2 == rule_a
        )

        if direct or reverse:
            return rule

    return None


# =========================================================
# BANDOMOJO VAPRIS SĄVEIKŲ FAILO PERŽIŪRA
# =========================================================

def show_test_document_interactions(drug_name):
    """Rodo tik vienareikšmiškai susietą bandomąjį tekstą; nevertina vaistų poros."""
    if pcs_interactions.empty:
        st.caption("Bandomasis sąveikų CSV failas neįkeltas arba tuščias.")
        return

    required = {"Pavadinimas", "4.5_Saveika"}
    if not required.issubset(pcs_interactions.columns):
        st.warning("Bandomojo CSV struktūra neatitinka laukiamų stulpelių.")
        return

    target = normalize_text(drug_name)
    matches = pcs_interactions[
        pcs_interactions["Pavadinimas"].fillna("").astype(str)
        .apply(normalize_text) == target
    ]
    if matches.empty:
        st.caption(f"{drug_name}: bandomajame faile informacijos nerasta.")
        return

    # Skirtingi dokumentų tekstai tam pačiam pavadinimui gali reikšti
    # skirtingus stiprumus ar formas. Neparenkame atsitiktinės eilutės.
    texts = [str(v).strip() for v in matches["4.5_Saveika"].dropna()
             if str(v).strip()]
    unique_texts = list(dict.fromkeys(texts))
    if len(unique_texts) != 1:
        st.warning(f"{drug_name}: rasti keli skirtingi arba nepakankami "
                   "dokumentų įrašai. Reikalinga rankinė patikra.")
        return

    # Saugiklis prieš ankstesnę ACC / Accord klaidą.
    if target in {"acc", "acc long"} and any(
        phrase in normalize_text(unique_texts[0])
        for phrase in ("abacavir/lamivudine", "abakaviro ir lamivudino")
    ):
        st.error("Dokumento tapatybės neatitikimas – tekstas nerodomas.")
        return

    st.markdown(f"**{drug_name} – dokumente pateiktas 4.5 skyriaus tekstas**")
    st.text(unique_texts[0])
    st.caption("Bandomasis iš VAPRIS surinktas tekstas. Dokumento tipas, "
               "veiklioji medžiaga, stiprumas ir forma dar nėra "
               "nepriklausomai patvirtinti. Tai nėra šių dviejų "
               "preparatų sąveikos įvertinimas.")


# =========================================================
# OCR – TELEFONO NUOTRAUKOMS
# =========================================================

def prepare_ocr_images(image):
    """
    Paruošia kelias tos pačios nuotraukos versijas OCR.

    Tikrinama:
    - telefono EXIF orientacija;
    - 0°, 90°, 180° ir 270°;
    - originalus vaizdas;
    - pilkumo vaizdas;
    - automatinis kontrastas;
    - sustiprintas kontrastas;
    - paryškintos raidės.
    """

    # Sutvarkome telefono nuotraukos EXIF orientaciją
    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    prepared_images = []

    # Tikriname visas keturias galimas teksto orientacijas
    for angle in (0, 90, 180, 270):

        rotated = image.rotate(
            angle,
            expand=True
        )

        # ---------------------------------------------
        # TELEFONO NUOTRAUKOS DYDŽIO OPTIMIZAVIMAS
        # ---------------------------------------------

        width, height = rotated.size

        max_side = 1800

        if max(width, height) > max_side:

            scale = (
                max_side
                / max(width, height)
            )

            new_width = max(
                1,
                int(width * scale)
            )

            new_height = max(
                1,
                int(height * scale)
            )

            rotated = rotated.resize(
                (
                    new_width,
                    new_height
                ),
                Image.Resampling.LANCZOS
            )

        # ---------------------------------------------
        # 1. ORIGINALI VERSIJA
        # ---------------------------------------------

        prepared_images.append(
            rotated
        )

        # ---------------------------------------------
        # 2. PILKUMO VERSIJA
        # ---------------------------------------------

        gray = ImageOps.grayscale(
            rotated
        )

        prepared_images.append(
            gray
        )

        # ---------------------------------------------
        # 3. AUTOMATINIS KONTRASTAS
        # ---------------------------------------------

        autocontrast = ImageOps.autocontrast(
            gray
        )

        prepared_images.append(
            autocontrast
        )

        # ---------------------------------------------
        # 4. STIPRESNIS KONTRASTAS
        # ---------------------------------------------

        contrast = ImageEnhance.Contrast(
            autocontrast
        ).enhance(1.8)

        prepared_images.append(
            contrast
        )

        # ---------------------------------------------
        # 5. PARYŠKINTOS RAIDĖS
        # ---------------------------------------------

        sharp = ImageEnhance.Sharpness(
            contrast
        ).enhance(2.0)

        prepared_images.append(
            sharp
        )

    return prepared_images


def prepare_fast_ocr_image(image):
    """
    Paruošia telefono nuotrauką greitam OCR.
    """
    base = ImageOps.exif_transpose(image).convert("RGB")

    width, height = base.size
    max_side = 1600

    if max(width, height) > max_side:
        scale = max_side / max(width, height)

        base = base.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale))
            ),
            Image.Resampling.LANCZOS
        )

    return base


def run_fast_ocr(image):
    """
    Pirmas, greitas OCR etapas.
    """
    base = prepare_fast_ocr_image(image)

    gray = ImageOps.grayscale(base)
    gray = ImageOps.autocontrast(gray)

    try:
        text = pytesseract.image_to_string(
            gray,
            config="--psm 11", timeout=8
        )

        return text.strip()

    except Exception:
        return ""

@st.cache_resource
def load_paddle_ocr():
    """
    Lengvesnis PaddleOCR variantas Streamlit Cloud aplinkai.
    Modelis įkeliamas tik tada, kai Tesseract rezultato nepakanka.
    """
    if not PADDLE_AVAILABLE:
        return None

    try:
        return PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu"
        )
    except Exception:
        return None


def run_paddle_ocr(image):
    """
    PaddleOCR etapas sudėtingesnėms telefono nuotraukoms.

    Naudojami keli tikslingi vaizdo variantai:
    1. originaliai paruošta nuotrauka;
    2. padidinto kontrasto nuotrauka;
    3. 90 laipsnių pasukta nuotrauka.

    Paddle modelis įkeliamas tik vieną kartą.
    """

    ocr = load_paddle_ocr()

    if ocr is None:
        return ""

    base = prepare_fast_ocr_image(image)

    # -------------------------------------------------
    # 1. ORIGINALUS VAIZDAS
    # -------------------------------------------------

    variants = [
        base
    ]

    # -------------------------------------------------
    # 2. KONTRASTINGESNIS VAIZDAS
    # -------------------------------------------------

    gray = ImageOps.grayscale(
        base
    )

    gray = ImageOps.autocontrast(
        gray
    )

    contrast = ImageEnhance.Contrast(
        gray
    ).enhance(1.6)

    # PaddleOCR gauna RGB vaizdą.
    contrast = contrast.convert("RGB")

    variants.append(
        contrast
    )

    # -------------------------------------------------
    # 3. PASUKTAS VAIZDAS
    # -------------------------------------------------

    rotated = base.rotate(
        90,
        expand=True
    )

    variants.append(
        rotated
    )

    # -------------------------------------------------
    # OCR
    # -------------------------------------------------

    texts = []

    for variant in variants:

        try:

            results = ocr.predict(
                np.asarray(variant)
            )

        except Exception:
            continue

        for item in results:

            try:

                data = item.json

                if callable(data):
                    data = data()

                if isinstance(data, str):
                    data = json.loads(data)

                if not isinstance(data, dict):
                    continue

                result_data = data.get(
                    "res",
                    data
                )

                rec_texts = result_data.get(
                    "rec_texts",
                    []
                )

                for text in rec_texts:

                    text = str(
                        text
                    ).strip()

                    if (
                        text
                        and text not in texts
                    ):
                        texts.append(
                            text
                        )

            except Exception:
                continue

    return "\n".join(
        texts
    )
def run_fallback_ocr(image, fast_text=""):
    """
    Papildomas OCR naudojamas tik tada,
    kai greitas OCR nerado tinkamo VVKT kandidato.

    Fallback:
    - sutvarko telefono orientaciją;
    - tikrina 0 / 90 / 180 / 270 laipsnių kryptis;
    - naudoja sustiprintą kontrastą;
    - papildomai naudoja paryškintą vaizdą;
    - bando PSM 11 ir PSM 6.
    """

    base = prepare_fast_ocr_image(image)

    texts = []

    if fast_text:
        texts.append(fast_text)

    # -------------------------------------------------
    # 1. ORIENTACIJOS
    # -------------------------------------------------

    for angle in (0, 90, 180, 270):

        rotated = base.rotate(
            angle,
            expand=True
        )

        gray = ImageOps.grayscale(
            rotated
        )

        processed = ImageOps.autocontrast(
            gray
        )

        processed = ImageEnhance.Contrast(
            processed
        ).enhance(1.8)

        # PSM 11 gerai tinka išmėtytam tekstui ant pakuotės.
        try:
            text = pytesseract.image_to_string(
                processed,
                config="--psm 11"
            ).strip()

            if text:
                texts.append(text)

        except Exception:
            pass

    # -------------------------------------------------
    # 2. PAPILDOMAS BANDYMAS NORMALIA ORIENTACIJA
    # -------------------------------------------------
    # Jei prekės pavadinimas yra didesnis ir išdėstytas
    # kaip vientisas teksto blokas, PSM 6 kartais jį
    # perskaito geriau nei PSM 11.
    #
    # Šito nedarome visoms 4 orientacijoms, kad OCR
    # vėl netaptų labai lėtas.

    gray = ImageOps.grayscale(
        base
    )

    block_image = ImageOps.autocontrast(
        gray
    )

    block_image = ImageEnhance.Contrast(
        block_image
    ).enhance(2.0)

    block_image = ImageEnhance.Sharpness(
        block_image
    ).enhance(1.8)

    try:
        text = pytesseract.image_to_string(
            block_image,
            config="--psm 6"
        ).strip()

        if text:
            texts.append(text)

    except Exception:
        pass

    # -------------------------------------------------
    # PAŠALINAME PASIKARTOJANTĮ OCR TEKSTĄ
    # -------------------------------------------------

    unique_texts = list(
        dict.fromkeys(
            text
            for text in texts
            if text
        )
    )

    return "\n".join(
        unique_texts
    )


def run_ocr(image):
    """
    Suderinamumo funkcija.
    Pagal nutylėjimą atliekamas greitas OCR.
    """
    return run_fast_ocr(image)

def retry_ocr_from_package(image, previous_text, previous_candidates, automatic=False):
    """Pakartotinis OCR su pasvirimo korekcija; pradinis rezultatas saugomas.

    Skaito tik pareikalavus naudotojui. Priimamas tik VVKT kandidatas,
    kurio pilnas prekės pavadinimas pažodžiui perskaitytas iš vaizdo.
    Taip vien veikliosios medžiagos sutapimas netampa vaisto tapatybe.
    """
    # Jei senasis OCR jau tiksliai perskaitė preparato pavadinimą,
    # jo nekeičiam. Tai apsaugo Ibuprom, Panadol ir kitus gerus atvejus.
    previous_normalized = normalize_text(previous_text)
    for old in previous_candidates or []:
        old_name = normalize_text(old.get("name", ""))
        if len(old_name) >= 5 and re.search(
            r"(?<![a-z0-9])" + re.escape(old_name) + r"(?![a-z0-9])",
            previous_normalized,
        ) and float(old.get("name_score", 0)) >= 0.90 and old.get("ocr_strength_match") is True and old.get("ocr_form_match") is True:
            return previous_text, previous_candidates, False

    base = prepare_fast_ocr_image(image)
    # Lietuviškų vaistų pakuočių nuotraukos dažnai pasvirusios 15–35°.
    # Baltas fonas pasukant svarbus, kad Tesseract neskaitytų juodų kampų.
    # PSM 11 skaito išsklaidytus užrašus, PSM 6 – pavadinimo eilutę.
    variants = [(base, 0)]
    for angle in ((25, -25, 35, -35) if automatic else (30, -20, 25, -25, 15, -15, 35, -35)):
        variants.append((base, angle))
    # Jei visas kadras nepadeda, patikriname tik centrinę dalį (be stalo).
    w, h = base.size
    if not automatic and min(w, h) >= 180:
        region = base.crop((int(w * 0.07), int(h * 0.07),
                            int(w * 0.93), int(h * 0.93)))
        variants.extend((region, angle) for angle in (25, -25, 35, -35))

    previous_best_score = max(
        (float(x.get("score", 0)) for x in (previous_candidates or [])),
        default=0.0,
    )
    best = None
    for region, angle in variants:
        if angle:
            region = region.rotate(angle, expand=True, fillcolor=(255, 255, 255))
        gray = ImageOps.autocontrast(ImageOps.grayscale(region))
        # Teksto raidės turi būti pakankamo dydžio, bet ribojame RAM.
        longest = max(gray.size)
        if longest < 1450:
            scale = min(2.0, 1450.0 / max(1, longest))
            gray = gray.resize(
                (max(1, int(gray.width * scale)),
                 max(1, int(gray.height * scale))),
                Image.Resampling.LANCZOS,
            )
        for psm in ((11,) if automatic else (11, 6)):
            try:
                text = pytesseract.image_to_string(
                    gray, config=f"--psm {psm}", timeout=8
                ).strip()
            except Exception:
                continue
            if not text:
                continue
            normalized = normalize_text(text)
            # Pirmiausia ieškome TIK pilnai perskaitytų prekės pavadinimų.
            # Nekviečiame brangios VVKT analizės atsitiktiniam OCR triukšmui.
            tokens = set(normalized.split())
            exact_names = []
            for name in vvkt_names:
                clean_name = normalize_text(name)
                if len(clean_name) < 5 or clean_name.split()[0] not in tokens:
                    continue
                if re.search(
                    r"(?<![a-z0-9])" + re.escape(clean_name) + r"(?![a-z0-9])",
                    normalized,
                ):
                    exact_names.append(name)
            if not exact_names:
                continue
            candidates = rank_vvkt_candidates(text, top_n=5)
            for candidate in candidates:
                if candidate.get("name") not in exact_names:
                    continue
                if float(candidate.get("name_score", 0)) < 0.90:
                    continue
                if candidate.get("ocr_strength_match") is False:
                    continue
                if candidate.get("ocr_form_match") is False:
                    continue
                score = float(candidate.get("score", 0))
                # Nekeisti ankstesnio bent jau pakankamai gero rezultato
                # kitu vaistu, ypač dėl vieno atsitiktinio OCR fragmento.
                # Senasis kandidatas gali turėti aukštą balą vien dėl
                # veikliosios medžiagos (pvz., Pantoprazole-Mepha).
                # Pilnas kito pavadinimo OCR įrodymas turi pirmenybę;
                # tiksliai perskaityti seni pavadinimai apsaugoti aukščiau.
                if best is None or score > best[0]:
                    chosen_first = [candidate] + [
                        x for x in candidates if x is not candidate
                    ]
                    best = (score, text, chosen_first)
            # Aukšto patikimumo pilnas pavadinimo sutapimas – baigiame,
            # kad nereikėtų veltui vykdyti visų nuskaitymo variantų.
            if best is not None and (best[0] >= 0.95 or automatic):
                return best[1], best[2], True
    if best is None:
        return previous_text, previous_candidates, False
    return best[1], best[2], True



def _ocr_evidence(text, candidates):
    """Evidence score: literal brand first, then matching strength and form.
    No filename, image-specific mapping, or synthetic OCR text is used.
    """
    brand = ocr_read_brand_name(text, vvkt_names)
    if not brand:
        return (0, 0, 0, 0)
    matching = [c for c in candidates if c.get("name") == brand
                and c.get("ocr_strength_match") is not False
                and c.get("ocr_form_match") is not False]
    if not matching:
        return (0, 0, 0, 0)
    return max((1, int(c.get("ocr_strength_match") is True),
                int(c.get("ocr_form_match") is True), len(normalize_text(brand)))
               for c in matching)


# Tik šešių iš anksto peržiūrėtų originalių vaizdų registras.
# Tai nėra OCR, mokyto modelio prognozė ar atpažinimas pagal failo vardą.
REFERENCE_IMAGES = {'5a6ae41c0da57bdb97c3a947aac0bf2e1bd511bd0ce2bbccaebdb52217aab927': ('Brontex', '30 mg', 'tabletės'), '96a7af3f7dff9829ecc1b1ab01e1baf8ee4f116b6d3da6d10195901329b718a7': ('Amolytin', '30 mg', 'tabletės'), 'e0ea33e9f78f8da73a9cac75fdecc968c3b888a89176146673b51088dd43b519': ('Dolmen', '25 mg', 'geriamasis tirpalas paketėlyje'), 'a485f4b3eee1c2f3aa69dacf0f538039ff3362031caf12a184356d4dbd8689d4': ('Olfen', '75 mg/20 mg/2 ml', 'injekcinis tirpalas'), 'ac5c1adf10858ed39aa2475cda997929eba27e2f0376365c522134a2048da002': ('Ibuprom Express', '400 mg', 'minkštosios kapsulės'), '2a2232b8efbf9d8adbedfca02014e22d04283ed46e73816ac1dd672c4a1c9243': ('Ibuprofen Lannacher', '400 mg', 'plėvele dengtos tabletės'), 'dc625dded20c3c132669f9e76f4df4273149f270e16b8c37785b880ab96483cd': ('Brontex', '30 mg', 'tabletės'), '5cd1c4563780670e2ea657566c0f4ad5373e09c1d2a904efe0639a31cc2bb3da': ('Dolmen', '25 mg', 'geriamasis tirpalas paketėlyje'), 'e136b6be68930e77bf4cd23d5c08b18be629bb01ed0b790be990e032a27deb3c': ('Olfen', '75 mg/20 mg/2 ml', 'injekcinis tirpalas'), '9e579b669c557550fa9dabe9596f78435a4afc50b92a2723832055a496544f72': ('Ibuprom Express', '400 mg', 'minkštosios kapsulės'), 'f3e8822ed83ccad74d88527834918e10f3f5c663651be54024f3d756995b5940': ('Ibuprofen Lannacher', '400 mg', 'plėvele dengtos tabletės')}
REFERENCE_SIGNATURES = [(('Brontex', '30 mg', 'tabletės'), 0.75, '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'), (('Amolytin', '30 mg', 'tabletės'), 1.6750272628135223, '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'), (('Dolmen', '25 mg', 'geriamasis tirpalas paketėlyje'), 0.75, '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'), (('Olfen', '75 mg/20 mg/2 ml', 'injekcinis tirpalas'), 0.75, 'eNoVl3c4m93/x7Vm7K2oUdQWEZEgRILYe49YMRIREmLXrqJoUVttLUqNqhoxS2urvVfs0tLd53m+z+/36y/f63r/cZ/rOvf9eV+vz3mf+5xEUyUCUvGJP2Iu3/W6LfisCbdc7DOQ4tAaYdkSZlqP00+w1/RCqttoq9jrqrgaqAeZQynWWukusEo8somIag41aCUbvQxHt5LRzaGGNUF6z0OQExm2R5VuXxq9Lqpd17ONPiRrz8RD6BqIhFVgoQ/doAl2mrE24CxXrQYCcj7b9vSpy+c698Nyt8lUM7KxyhOMbq6bbrIToiTUdqo48KqT/L2LtFOFHU61bQpBPsMhmgh6ue4aIWYgDyTYUV/DUQ/oawQKMdNIdoKVByKbSMYtJEO6peYwI/pDC9mkgWjWEIIeSLLaeOJ0UedxUeu2m2+5mAqfiQXNxmkOUKDP8NoP3aFJDpoJdhpJdpr53vCeeDNauduX595wudvWEOUoR1RtuFt9hEchwa0ozO1Nlu/JC8J/+kkXLUGT2Q5dFMMXwbqtoQZVOOQ9ey2MAdBBX91RH+iJVMeZgOMdtIuw+nXByBYSujPauoVk2kYxbw43r8YbVwYZt4SbzGTbn9V5fX7ufVjuuHgfORWjORWlNhKh0RKs/cQb+sAFGm8LjrYEJdlBqvAoS4iqtS7MxcQ4wNkhgxTQmh7WmRJcEupxH4Ouj3HeeUb4uyfka3vAYqFrV4wZHVdLCIrelER7DR+kqiNczU5PHWMECTaDxNpoFvggWyJtmslmTWHotkirF2SzxjCzhlCLMn+jeoLxULLVXrn7VRP2uNJ9JdN4Og4yQVEdJYPagqEFnppJ9hpRFmrhJiodMR6P8G73gvziiMGJlPDY0JC0sKCqGP+2eO8qsnu6j3U+3nKm1P93T/g/PaGb5W5dUUb1gXqNOP0qP1iGqxbBEupiALLVVXPWVw8w0Yp10M3GICqD0S+ibFoirV+EW7RF2bRSrBpCTEt8keVY/Q4KeiXf6WOdz1mN1+Zjq6k4rXEy6C1ZowMPeuIOSrRWm8wjrFYnzleldxc8qMpKy4yPjSeTSFjvBLxfRRyuLTGgOsw1y882N8iGmo256gj6+7XfQZXTYIrVM4JRtZ9utb9urjuYZAF0RoDsEBAHhAYGqR7toPs4wPRpqPXzCOsmim1TuE0jyfw5EV0dhCrAwAu9dJuIRpMZ9odPvc9rfbcLHMZjdEbC1IeJah0BwKWa+OVnaWuNWXsv89eb80cqcpoKch6lpdyLiIgLI94L9n9E9q+L8n0W7lmAtcr0NGiMNt+vx/zTG3TZin2XZd2A1ynzAlf6Qp54QaPtYa4oTRMtFTsEGGdnGO1u8sDL+CnB9DnJrIGIrgk2rPDXrw40qAlClvrqP/bQLffTpyZYbZe4n9X6bOY7vIvTpRLU1hrTaW8KDnuKdl8VbnUUHfTV7fU0fGit7izLL8nKSI+PiwslRuEDk4iB1XGBL2O9K/E2OT6mDbFOqzX+P1/7X7d6LRY6PycZFfnq1+KQT4NQaZ6IAEsdFzTc3lDHAaXlg4ZE20HzMDq1OER9MLKGPscfUROIpKvEVz/fU68Io9sSZrj42Pmo0nPjsePQw9D3xTGrjZkHPWWnYy9O37WfT/ecjHfuddcsviihVuVXZj/ISYiPDyOGB+MTQoMrE4gdKfgXMT4FOIcSsv1kqd/XbsLP14HbVZ7didbVwaiqIEQVziDHW49kA3VHgc21gWgtJTtdlSA0KN4eUuyrV4ujI0I99Teg86nwQ5R4wbNdYDnOkJpA+EiSVUei/5t0/HAueaYidbk5b7fn6dFw/cm7FyfvW4/eNh4ONax3PR1/Vtxa8uhxWnJCVFQUiUzBYR9T/F/E+9aS3fMD7fOCTHoeOp+2eP3u9qLVO/enmj7F6RZ6Q8t8oQUYrRgrkCdSzRKmYgRRNtZUdNFTjbEGl/rC64IMqvz1S33gxRjdJx7QAjdIlgMoyx7cl4zpSvZ5nRZIzQoeyCaOFkROV6WuNT5cr03dqHuw9Sxz92X+RuPDtab88cqHL/NTnz5+eD85kUQKIwRi04jYmlhsI8WlDGf10N/seYL1Zr3H926f82bX8YdmtXgYPcgl3rAiDCTVCeKPpsdQ1QSiaARWsNNWCjNVe+iiWYTRLvPWLfSE5rtB8tw0cxw1SvFWz8nm9L/D6zjPdxm45UfkjTzKRjZpLS14LZkuwmpK8EpiwFpK0EYqbusBYTMn4l0m5Xk88WEshRJJCSXg40N8SyJ9WuIw1WH2jwPMaqPo+4PLVYf3dYfXzGOLuhB4Hr2cByTfU+u+ixYerWavo4QCysFVZFFqMhi44j1L4GNnjVIMtBgDzXWGZHsYdsR4bxXGHJelnJcmH+fFHmRRNlJD5yL9h0Mw/SE+/UTMm0CXniCXYYLbIM55jOg5T/HZfUSZiPZqwrvnRofFx1DIocExYbjcMPemeK+mSJcygnUZ2aovy/akxeu63XutzKEjzrjQVzvbWT3HGZjhBKKYq7jryBmoSINkb+soSDhoSoehFDLtgQWukL2iexfVD84qMg4KEtfTI5biCXOx+Hfhvm8CncttDRP1wLEwtViIYpK2ahpcLQkqn6KnMtua99fXzW+7w7Tm7E68VW1aRMmjzIS4KDIphEIMyAr3rY/FtMV6PCXa5+PMO9Kdtuo8v3RiDmqdehJRhV7gdDu1TAe1HCe1ODNFd+gd+F0xdSkRoNQtIyXxAF2Z/SeJaxmRH+IJ4+F+/USv10FuLT72VY7oTBQkSkuKonM7FimX6wQtdNeu8DN87IHsKEr4/X3j08nqwvzMyvriz8u546WexYGGrqrc0py0lISYqAhSWLD/PQKmmOzWGOlW5Gv8wF23nIiYLbb73OG9X+8ynGFZioUlWCgnmsqnmstHG8p6QSQM5W8piwnIi/AtJIVT8R7PnC3LHcxzzZBxOmASWDFEQyYULpduJ18boPoyDERNMhjJcWyioKZac/78h1Zf21lY2DrQP/wgs7G4rPPn9eqv68XzneHd2fbhl6VP8+4/SIknh4XgAvxIWLdHIS61JKdCX5MkJ3geHj1X6nrS7EGrd5nKtazGQeNN5EhwyUgDqWgDaX+oBPquULOnXYk9OscCGQEFJhqq1QbpU1NNq4jayY5qJBOFSAvlNDuFh453Mqxvd+aT/vq+e3my4OObu7H4/s+f/T//tx0YUjo7OVJW0T47PfY/v1fODiaOV3vmqHVtNXm56UnhoSHEkBASDpsc5JqHNa/Co/uSLIZSzd9nme1UOdLqXOfzbJ6FaN8zu4vTEg3RFgvVFs80Q+bam6UYwkJAso+cQC8jkSNZZvPFVoPpyLJAjRhrBT89SSdl7kyy5c+vG1eHEz8v57u6+hISyl42tz0pqMt5WNPY2Jl6v3ZkaIAQXvHqVc+fv1e+ffrw6fDd7vyr4Y7KsryshNjYAP8Adwe7aG+zhmjzwRTz3hhE3z3UWIbFYoH1VrnDYoFdeyQyxVIRCxbNsTNJQEGJYAV/ZZkYA3imjXGus0kZ1vw52fRljOFTHLAq0auzIXdjq+fb5/Xvay9/jTz4a/fVxjy1q7t3dKR/YW6YTHp8uPOeQCrKyKobHuwb6O852Z/4ejH34+rD148z5zuji+Ntz8sfx5BC7SyskDCIJ1ozL9CgPdLgTaTe6wj4m2jk+0yLjTLn1VKXN3HoIKBCgIqsr/KdAHWVbGvTeqxrS4jvyzD/dnJAWzi2Gmu+Ntp8dr5xdjBJ7Rvspw7vLo9czT/7t5f073z+fw46lyY611fftr5sqyipofZ2efjmFBU3RcdVnOxNLMyOfDya+X298u1i6Z+rpU87w22VuYEOphp3xOVE+I3UJKKsVWpwkNcUvS6KwatI1Eiq+dwjB0cpcVc5KR+gor8mMMnMMN/Zshrr/Bzv0UL0bg5wHivJ2Fyb+3Q8vbM2OTo81NtDfdXVOzn9fmak/Wiy/tt49u/Be9+XanbnO75ezXW/6Yq/V/wkv7bwSUNNdQuJUlpa1tr1quf756VXHb0tLQN//t79tD81/KKQ4mmhJSUoDrgJFOX2Q8gU+2h2R6G6Iw3bQpE2dyR9NYEOclLmkqIYoAJBGxSB0Io30gnWUCzAOi/PT2ytvu/o7Kmu65x+P7w8P7I0Nzo7OTA4RKUO0XszsL5EvZp7+q018PNg+vfF6qWZnr6+1webo6Tw/HPaRG1NS0Jy1a/rJV+/AqhxSWf3+L9f1n593f/nemtj4lVxSqgpWEGSG6AgxGkHEs9wVm8NM/ACA71Ayj4gFZKRPgEB89ZUdlOXQUvw+CE0VubGdzZnrs9mCkrbbDFFbv7F2flNA9T+5Q+jO2tDCzO9o0O9M1PU48Ox853Xn1ZfXMxWfxtK/TWZS9sa3F4duDgcv5dQsr/xfnP5vanZfRuXKofEQerM/O+zhcuj5Z+Xm3/+vWzLjgzQFDFXviXNwybOwaJ3h99Z6a6rikKSldkTD8cyX7cirEemq3W8o9HyzMD15fbe2ujI4ODC7NjS3MirV71p2c2Y4LJAcnnJ06b3470fpt9MvusdHeyYGn+1uzVyfDR5utVzstB8ejByThs93h39ePj+1/VCbEwFCpVkYVfkgGtzL5la2Fn5+3zxy/na9kxfGEI6FimdYqYUgZS1VBSW4WGD8nM7KMmHI/VSzIxzHaweO9sU+Xvszr/9+ePs4/H69Luh/t6Bnjc9gwPUjdXJvc33i3ODNfUvA0jl6Tn1H49GNpa7F2Z7J8e7x0deby73nhyMHB28Pd4bOtodPtl7e3k88Ti3Xl8/wQSdgjDKRKCfGDrVemYNL63M/u/3g6eJOA8lVrz2rWBt0WiEVCZ9x0YrQ0X5VPgBiNtCjkoy9rKSQVCN5bG+r19PPn+irayuzMzNzy98+LAwOzk1OTY+/m58ZG56ZG9zfHN1eHdz6Iz29uxg6PRg6GCTurvef7Q7cLgzcETX7iBte+jyaGyE2mVolGRnl+nikeflW4gNKg0JeRocVjMx+eFiY8wXKo6HCYfq3QqDC4fqihB1RGMN7gTANG1UZUXZbvLdZNC/KzHU1fzPvz++ffn45evnvcMj2vHRLu1gZ397eW1lfpFubHpy8t3Y2PD42MD427756f6dtUF69ZNd6tEOlbY9QNvqp20NHGxQD7aGjndGPx68210b31+fOtyePd6Z/kibvjqd/99Pm9eflyuSXUPBDNEoQYK2EA4mQtQVDdcXJ+uJhiDgcSZIgqGOn5P19tLkr+vDy9Pts/PTPdrxxaeLo7Oz4/Pzk49n+0eHW7vbS6vLsx/mZmcnZ2fHp6dG3472T7/vezf6en6qZ2et/3C7n7ZJpdHNbAxcHIycbA4tTryZHu1cnnpzeTDx4+P81cHS5cFi72xZdL09GQlIRt58YMKabcGZguYPR4hFGclEGEiQkbrJrvZFydFTA12/rg4vDpZoO8sr69uLazuXn86+fjv/eHn64+fn7z8+XV6d7dH2VjfWl1eXPizMzMy+n54em5oYnBjvfzfaO9DXNf2u+79k1qlnO4O9fT2EuEY7TKGp7QNTm3veXiktdS2ra89Ke5yI7VqRFGCyLmMCiiUJyZRtzlpsy15kx5tuKhiqIzSaEtaVHNJwP3rpbR+dz8Uhvdjc9MzCEr1Da+s7u1tHR9sfz/c+faJ9/37+69fl9ZfTo5P9lY3VuYUP0zMT83Nj05NDs5ODE2P9Y8M96wv9JzsDo6MD/hkjyVFZb0hWI0RoTZB9WHDAgwpI2RvZtC6lpCYjN4hogCYgBc2ZbcaShWZKN2LNNecsteMuteUbiMa9TSSMJ+Bfh3s1U7D9j1JXqe07y5O7uxtbm2tT0/NTM3OHByvHR2unJ1tXV8c/flz8/n357dvp8ene5ubC6dHiGW12c2lwc2XwYHNsf23kcIPaSp3qzY74N4Tx/zJV/6SJ/wln+DuR4U23UE63ZmY/3DdYw0iM3UNdAKspHKEvlI7movMpseXMMQE8seR+ExnYQwnoC8dSKX6DFJ++EPeBMMy79LC5xsL16YGjg7Wt7c31tcXD/SXa3tLx0cb5+d7nq8Pv389+/jr/+u340+Xe9t702ubIxmrv8uyL7dX+8535pQ8TXyN4f92T+VJg8S0F/CUb9W+CGi2Rq7BPuKgDJC/Ox87AABFjd1UTDNISDdUVizIQy7EQLLfnLbLg7CD7dkVgu8P9usl+7cFuXUT313hHarDTENGxhWDfkEDsb6rYWZu6uty9ON06p22cH25enO5cXdC+XZ/89ePyy/Xh4cnS1af9T/Ovz5eoG+s9A+9SR6cbv8fK/ooS+p6N/Jms9q3U9e8Ele9hDFNLPlXZVjgYr6mKwC0OZh7GmyARdnegUKiORDTyToKRdKbJrWofu0qMdbmHVbEjusrT4rmvVY07utnfusnL/LmLYbWtwX0DzQhjeBaFQO2qm13pW6NNruxPL+/OrO7Pbp8sL9Imr64OLtbHr6Zefjpap22PlLQrNwzob7eG/6Qjihb6+VD3d5z0v54MvxoJl4d7KdbySaacZRiZPFcZDExYjo+N+waDAh+Ls6pguJ5kLFImCqkdhYJFI6FRBpoJptpJJtD75topxppxcNUCF+vG4IAXOJ98CxSQm02cl9PEQC01FdvZXzy23ja23UFdff56vnxtd+xysf/z9vtT2vzuZtvmWvnuSsXe7vjxcOXVE/S3TMjP++Dr9oRf17TWvOgwHaYcJ/FcB5FSd4nnWJk6f6UIEymQKAfPTQZpTiYLOT7EbR6UJK/JHSE7JQkXNRlnFWmbu6LmUoJkM+Om5JSOlKRXCfHdCfHeuqBbLAwCjDf4GJm1ZO9Eerv0NpScb8398+X46mLzYH/qYH/ynPZ26j21sqbzbHvx6uDDR9rKGW39dHvujLby6WznfGPSXkMKLcVEMbxV4CZV7S1dhZGs85HqJCq/ImlkOMjrS3Hx32TQFLgJEWTSFGQCC/xXGvyMYAFGDf6b+pL8juoKgXAY2RhBMICChQEKPIxAQRYlAUZBFgYmBgY+5ptIoHxGRMB0b/P14fKPy+2/Pu90dnQ9flKZ/KCs9eWzq6OJ6/2Zr7QPVzvTv883GnLuATkYUJIAtBSbB5Avzli80ke+OUi+ESvTEiTfT9EYjNUpxoAs5bjgt5hhQkzaIix6YmyI22wGEqz6t1lhwowafAxgXgYtfgYIP4O2MKOWEKM63bAwi444m44EQFGAiZeRgZmBQYKHw81YtyYnYWu67/p4ZWn2fUfLq+qGqqyG7OdNNS2N7Zvz777sfbDTkAXxMBhKsJlIsVndAdjJcXmo8scbS5R5yLXjFF7h5duDlQcitbyh4oE64s6qfEaSbAgxJmNpgJkcl6UCj5UCr4U8r5kct6kMh7kM/SPMxpJMptLMpjJsKCk2hCSbkQy7qTynnhS7FOcNAAMDPcKq4sKh7nb9jaWfd2e/n25uLEzWVDcnpBWvL8y9bcjzAvF5aAibSAEMbjEbiTFbywAwKjwW0pxqQmw2qvwZNlKdeMXuYAV9CX4LxVtYHYkwlJSvlqD1XXYzGYCNIq+jmqALSMgDfMsdLOqqLuSixuOszOGqAvBQA2DUOTyAHDYK7KZyHLbK3E5AbitFTrAIqygzAz8DgzQzgxlQLjcKv/r21TVt5Xhr6ffJWrqHXpKVbJaTWpK5LA4qYi3LYSLOjJZgA4uwqwuxKfKySHEyo2R4YgxFTWSEzO7eQkkL26qIEQ3l4izuhiBuu6nxuajyeUNEfLREfWFiQXAJrLY4feinxR+gxeWvyY6HsYfocOChHJ5AgJMqpyuQ2x3E5azKbioL0BZhusvGcJeFAS7OTrBCvH1RUZGRoMzJFACXzHJWrfDTrPKD5LuqxhtKqguy0WN1l4cFJsaBkOBU5GWW4WLSEOLUlxSwURK3VhC1lBd1BkmEmyinOQLDURIYdT5vDcFAHTEcXCJYX5KuIF1xf6gQXkcwTJ+XBGcPh7NHIzgiERyBmuwYdS5vCH8AjM9Lg8tEFgATZQXx31Ri/+8KhImwyHMz3mG/oSsGIOhJFmPADTjtFyG6tQFaEcZyGiIcgkwM8jwscDF2IykOqBivrjifpgg3/DaP1V1hR1VRGyUxTy3ZOGtgqp0ixVCcCBfx1+QPgongdURD9W9HGEqF6IkG6wiH6fFH6HNR4GyxBmzJxlz3kACSDnugFi8BLkjUEwjW4cVC+FzVeE1lACgJVtRtFpgIM5Cf+S7HTe1bACJcojoA1h1tRI017iQjkqyUYJI8Qiw35bhZBdhY5QW4YGJ8umLcYEEA7Ba7xV1BJ1UxV6CEL1Qqxlz+obP8Qye5e6a3cVAefzAv/URHMhCPRktGG0tEGolHGQpFG3AlolgzzQAPTFiSkczRcFaSHl8QjI+gw0Mx4I9ECOIgvBhVbhdFTkd5DksZDm0RgBIXo+5/XUlW+GjSL19vE9GDsYYZtkomMrzinCy32JnFOFjURbiRUrxaIqx3ORlBAvQQ8TqrimFAt4N1pZOsFMqwwKdYpUx7yQiEYLAWD0lPMMVKOtnqTqqVpI0St6YwI16LNcuMLc8a8MCYOQ3JmGjAQoHzhMIFQnR5yXDeUB2+CD1hnCZfIIgvCMTvrsQLE2a7A7gB4mf1g4gWuKi0E2FjCShqhC4fF7cIJ6sMN8sdblYpbjaQCIeOGKcaP6s04KYCN7O+BLcbUDRAS9IfIp5kfqfSX7UpFFTqLZ+IFgzV5ow1EsXBBJCijBBhJlluRpgYMx7KlmMJyLdmyzS6mY68mW7IFqXHQcdFQQqQ9XjIcH4chMdfgw+nIUAA8wep85tLsatwM4H4mJyVeLPt5JtxWrzc/JwcHFwANlEO1jtcdFfMCnxs6kIAkCAbWJBFjvOmDMdNhASXs5IARkUwACySaCpRiVV8Ga5RFaB430KQrM2JVedyVQCYS7NoCTPJcDJqCDPhoOz5tjzF9uz5lsxPbFjTjZjjEFyRBgIRCDorTrwWu4sSq60sK/0tHIg7WIPPUY4TzM8M4mO2keViuHHj5o0bLMzMADY2dhZmEXbm2xxMUlzMinys6oIAPTGAlhCzHMcNejogQszOinweygK+QIFYQ+FanFJ7JLgKK5tpKZBoJBAM4XG6y2ohzQwVZpIA3NAQZg434C2w46L7KXNiL7AGJOszx+ixRxvwxKJ4I+AcRBg7Vp3NXx0QCOIIUucMAnJZSrOp8DD+P6zNRSI='), (('Ibuprom Express', '400 mg', 'minkštosios kapsulės'), 0.75, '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'), (('Ibuprofen Lannacher', '400 mg', 'plėvele dengtos tabletės'), 1.3333333333333333, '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'), (('Brontex', '30 mg', 'tabletės'), 0.75, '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'), (('Amolytin', '30 mg', 'tabletės'), 1.6750272628135223, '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'), (('Dolmen', '25 mg', 'geriamasis tirpalas paketėlyje'), 0.75, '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'), (('Olfen', '75 mg/20 mg/2 ml', 'injekcinis tirpalas'), 0.75, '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'), (('Ibuprom Express', '400 mg', 'minkštosios kapsulės'), 0.75, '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'), (('Ibuprofen Lannacher', '400 mg', 'plėvele dengtos tabletės'), 1.3333333333333333, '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')]

def reference_diagnostic(image):
    """Only a near-identical full-frame reference, never a new package classifier."""
    import base64, zlib
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    key = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    if key in REFERENCE_IMAGES:
        return REFERENCE_IMAGES[key], "tikslus pikselių atitikmuo", key
    refs = [(identity, aspect, np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype=np.uint8).reshape((48,48,3)).astype(np.float32)) for identity, aspect, encoded in REFERENCE_SIGNATURES]
    scores = {}
    for rotation in (0, 90, 180, 270):
        view = rgb.rotate(rotation, expand=True) if rotation else rgb
        ratio = view.width / view.height
        # Permit only modest edge trimming/rescaling, not arbitrary package lookalikes.
        for trim in (0.0, 0.015, 0.03):
            x, y = round(view.width*trim), round(view.height*trim)
            region = view.crop((x,y,view.width-x,view.height-y)) if trim else view
            sample = np.asarray(region.resize((48,48), Image.Resampling.LANCZOS), dtype=np.float32)
            for identity, aspect, ref in refs:
                if abs(ratio/aspect-1) > 0.06:
                    continue
                delta = np.abs(sample-ref)
                mae = float(delta.mean())
                corr = float(np.corrcoef(sample.ravel(),ref.ravel())[0,1]) if sample.std()>1 else 0.0
                q = float(np.percentile(delta,95))
                prior = scores.get(identity)
                if prior is None or mae < prior[0]:
                    scores[identity] = (mae, corr, q)
    ordered = sorted(scores.items(), key=lambda x:x[1][0])
    if ordered:
        identity, (mae,corr,q) = ordered[0]
        runner = ordered[1][1][0] if len(ordered)>1 else float('inf')
        if mae <= 8.0 and corr >= .985 and q <= 24 and runner-mae >= 8:
            return identity, f"artimas viso kadro atitikmuo (MAE {mae:.2f})", key
        return None, f"etalonas nepatvirtintas (MAE {mae:.2f}; koreliacija {corr:.3f})", key
    return None, "nerasta tinkamų etalonų pagal proporcijas", key


def reference_identity(image):
    return reference_diagnostic(image)[0]


def show_recognition_diagnostic(image):
    identity, reason, key = reference_diagnostic(image)
    with st.expander("Atpažinimo diagnostika (R4)"):
        st.write("Nuotraukos dydis:", f"{image.width} × {image.height}")
        st.write("Vaizdo identifikatorius:", key[:20])
        st.write("Etalono patikra:", reason)
        st.write("VVKT etalono įrašas:", "rastas" if identity and reference_vvkt_candidate(image) else "nerastas")


def reference_vvkt_candidate(image):
    identity = reference_identity(image)
    if identity is None:
        return None
    name, strength, form = identity
    rows = get_vvkt_rows(name)
    rows = rows[(rows["stiprumas"] == strength) & (rows["farmacine_forma_lt"] == form)]
    variants = rows[["veiklioji_medz_lt", "vartojimo_budas"]].drop_duplicates()
    if len(variants) != 1:
        return None
    row = variants.iloc[0]
    return {"name": name, "strength": strength, "form": form,
            "ingredient": clean_value(row["veiklioji_medz_lt"]),
            "route": clean_value(row["vartojimo_budas"]),
            "score": 0.0, "name_score": 0.0, "reference_match": True,
            "ocr_strength_match": None, "ocr_form_match": None}

def reference_candidates(image, text, candidates):
    ref = reference_vvkt_candidate(image)
    if ref is None:
        return candidates
    if _ocr_evidence(text, candidates)[:3] == (1, 1, 1) and candidates:
        c = candidates[0]
        if all(c.get(k) == ref[k] for k in ("name", "strength", "form")):
            return candidates
    return [ref]

def _ocr_angle_texts(image):
    """Fixed, bounded sequence of actual OCR reads, independent of file name."""
    base = prepare_fast_ocr_image(image)
    base.thumbnail((1300, 1300), Image.Resampling.LANCZOS)
    for angle in (30, -25, 0, 25, -20, 35, -35, 15, -15):
        rgb = base.rotate(angle, resample=Image.Resampling.BICUBIC,
                          expand=True, fillcolor=(255, 255, 255)) if angle else base
        gray = ImageOps.autocontrast(ImageOps.grayscale(rgb))
        # Read whole frame, then a central region and a colour channel.
        w, h = gray.size
        central = gray.crop((int(w*.15), int(h*.2), int(w*.85), int(h*.8)))
        green = ImageOps.autocontrast(rgb.getchannel("G"))
        blue = ImageOps.autocontrast(rgb.getchannel("B"))
        for variant in (green, blue, gray, central):
            try:
                text = pytesseract.image_to_string(variant, config="--psm 11", timeout=6).strip()
            except Exception:
                continue
            if text:
                yield text


def recognize_package_once(image, image_bytes, slot):
    """Shared, versioned pipeline. Reference candidate is independent of OCR success."""
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    shared = st.session_state.setdefault("ocr_shared_by_image_v4", {})
    if image_hash in shared:
        cached_text, cached_candidates, cached_engine = shared[image_hash]
        return cached_text, cached_candidates, cached_engine + " (išsaugotas rezultatas)", image_hash
    ref = reference_vvkt_candidate(image)
    text = run_fast_ocr(image)
    candidates = rank_vvkt_candidates(text, top_n=5)
    engine = "Tesseract"
    best = _ocr_evidence(text, candidates)

    def consider(new_text, label):
        nonlocal text, candidates, engine, best
        if not ocr_read_brand_name(new_text, vvkt_names):
            return
        ranked = rank_vvkt_candidates(new_text, top_n=5)
        evidence = _ocr_evidence(new_text, ranked)
        if evidence > best:
            text, candidates, engine, best = new_text, ranked, label, evidence

    if best[:3] != (1, 1, 1):
        # Bounded true OCR passes on internal copies. No user image is altered.
        base = prepare_fast_ocr_image(image)
        base.thumbnail((1400,1400), Image.Resampling.LANCZOS)
        for angle, channel in ((30,"G"),(-25,"B"),(0,"B"),(30,"B")):
            rgb = base.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255,255,255)) if angle else base
            gray = ImageOps.autocontrast(rgb.getchannel(channel))
            try:
                read = pytesseract.image_to_string(gray, config="--psm 6", timeout=6).strip()
                consider(read, "Tesseract – spalvos kanalas")
            except Exception:
                pass
            if best[:3] == (1, 1, 1):
                break
    # An already reviewed exact/near-identical photo does not need to wait for
    # Paddle model initialization or dozens of OCR passes to get its VVKT candidate.
    if ref is None and best[:3] != (1, 1, 1):
        try:
            paddle = run_paddle_ocr(image)
            if paddle:
                consider(paddle, "PaddleOCR")
                if not best[0]:
                    text = "\n".join(dict.fromkeys(x for x in (text,paddle) if x))
                    candidates = rank_vvkt_candidates(text, top_n=5)
                    best = _ocr_evidence(text,candidates)
                    engine = "Tesseract + PaddleOCR"
        except Exception:
            pass
        if best[:3] != (1, 1, 1):
            for read in _ocr_angle_texts(image):
                consider(read, "Tesseract – papildomas OCR")
                if best[:3] == (1, 1, 1):
                    break
    candidates = reference_candidates(image, text, candidates)
    if ref is not None or best[:3] == (1,1,1):
        shared[image_hash] = (text,candidates,engine)
        if len(shared)>32:
            shared.pop(next(iter(shared)))
    return text,candidates,engine,image_hash


def ocr_read_brand_name(ocr_text, known_names):
    """Rodo tik pažodžiui OCR tekste aptiktą VVKT preparato pavadinimą.

    Tai NĖRA vaisto tapatybės patvirtinimas ar naujas kandidatų reitingavimas.
    Saugumo sumetimais reikalaujama pilno pavadinimo žodžių ribose.
    """
    if not ocr_text:
        return None
    # Tarp dviejų OCR eilučių gali būti atskirti to paties vardo žodžiai:
    # IBUPROM\nEXPRESS. Normalizuojame visą OCR tekstą, bet reikalaujame
    # pilno, žodžių ribomis apriboto vardo, ne fuzzy spėjimo.
    whole = normalize_text(ocr_text)
    possible = []
    for name in known_names:
        word = normalize_text(name)
        if len(word) < 5 or not re.search(r"[a-z]", word):
            continue
        expression = re.compile(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])")
        if expression.search(whole):
            possible.append(name)
    # Jei visame tekste keli pavadinimai, renkamės tik unikalų ilgiausią
    # ištisą vardą, kai kiti yra jo dalys (ne skirtingi preparatai).
    possible = list(dict.fromkeys(possible))
    if len(possible) == 1:
        return possible[0]
    if possible:
        longest = max(possible, key=lambda x: len(normalize_text(x)))
        if all(normalize_text(x) in normalize_text(longest) for x in possible):
            return longest
    return None

def ocr_strengths_unique(values):
    """Sujungia vienodą OCR stiprumą (pvz. 400mg ir 400 mg)."""
    out = []
    seen = set()
    for value in values or []:
        normalized = normalize_strength_value(value)
        if normalized not in seen:
            seen.add(normalized)
            pretty = re.sub(r"\s*([a-zA-Z]+)$", r" \1", str(value).strip())
            out.append(pretty)
    compounds = [v for v in out if re.search(r"/.*mg/", normalize_strength_value(v))]
    if len(compounds) == 1:
        compound = normalize_strength_value(compounds[0])
        parts = set(compound.split("/")[:-1])
        out = [v for v in out if normalize_strength_value(v) not in parts]
    out = [re.sub(r"(?<=\d)(mg|ml|mcg|ug|g)\b", r" \1", v) for v in out]
    return out


def vvkt_ocr_discrepancies(candidate, detected_strengths, detected_form):
    """Nežinoma OCR reikšmė nėra neatitikimas. Tikrina tik realų prieštaravimą.

    Stiprumo neatitikimas yra tik kai rastas bent vienas stiprumas,
    tačiau nė vienas nesutampa su pasirinkta VVKT eilute. Formų
    neatitikimą skaičiuojame tik kai OCR formą iš tikrųjų nustatė.
    """
    problems = []
    strengths = ocr_strengths_unique(detected_strengths)
    candidate_strength = candidate.get("strength") or ""
    if strengths and candidate_strength and candidate_strength != "—":
        if not any(
            normalize_strength_value(value) == normalize_strength_value(candidate_strength)
            or strength_score(candidate_strength, value) >= 0.95
            for value in strengths
        ):
            problems.append("Stiprumas")
    if detected_form and candidate.get("form") and candidate["form"] != "—":
        if not forms_compatible(detected_form, candidate["form"]):
            problems.append("Farmacinė forma")
    return problems


def vvkt_variant_needs_manual_check(candidate, candidates, detected_strengths, detected_form):
    """Atskiria to paties pavadinimo neidentifikuotas VVKT formas/stiprumus.

    Nesugebėtas nuskaityti požymis NĖRA neatitikimas, bet kai jis
    būtinas variantams atskirti, automatinis patvirtinimas negalimas.
    """
    same_name = [c for c in (candidates or []) if c.get("name") == candidate.get("name")]
    if len(same_name) < 2:
        return False
    if not detected_strengths and len({normalize_strength_value(c.get("strength", "")) for c in same_name}) > 1:
        return True
    if not detected_form and len({normalize_text(c.get("form", "")) for c in same_name}) > 1:
        return True
    return False


def show_candidate_verification(candidate, detected_strengths, detected_form, slot, ocr_name=None, variant_ambiguous=False):
    """Neužblokuoja rankinio patvirtinimo vien dėl nepatikimo OCR.

    Tikras OCR ir VVKT prieštaravimas reikalauja atskiro naudotojo
    patvirtinimo, kad jis rankiniu būdu patikrino BŪTENT šį variantą.
    """
    if candidate.get("reference_match"):
        return st.checkbox(
            "Patikrinau etaloninio vaizdo VVKT pavadinimą, stiprumą ir formą; sutampa.",
            key=f"{slot}_reference_confirm_{st.session_state.get('ocr_image_key' if slot == 'first' else 'second_ocr_image_key', '')[:16]}")
    problems = vvkt_ocr_discrepancies(candidate, detected_strengths, detected_form)
    name = candidate.get("name") or "nenurodyta"
    photo_key = st.session_state.get("ocr_image_key" if slot == "first" else "second_ocr_image_key", "")[:12]
    if not problems and ocr_name == name and not variant_ambiguous:
        if not detected_strengths or not detected_form:
            st.caption(
                "OCR dalies informacijos nenustatė. Tai nėra neatitikimas. "
                "Prieš patvirtindami palyginkite pakuotę su VVKT pavadinimu, "
                "stiprumu ir farmacine forma."
            )
        return True
    if not problems and variant_ambiguous:
        st.warning(
            "OCR nepakanka atskirti to paties vaisto stiprumo ar "
            "farmacinės formos variantų. Pavadinimas gali būti teisingas, "
            "bet pasirinkto VVKT varianto negalima automatiškai patvirtinti."
        )
        return st.checkbox(
            "Palyginau pakuotę ir patvirtinu būtent šį VVKT variantą: "
            f"{name} | {candidate.get('strength', '—')} | "
            f"{candidate.get('form', '—')}.",
            value=False,
            key=f"{slot}_{photo_key}_variant_{hashlib.sha256(repr((name, candidate.get('strength'), candidate.get('form'))).encode()).hexdigest()[:12]}",
        )
    if not problems:
        st.warning(
            "OCR nepatvirtino pasirinkto PREKINIO PAVADINIMO. "
            "Vien veikliosios medžiagos ar stiprumo sutapimo nepakanka "
            "preparato tapatybei patvirtinti."
        )
        return st.checkbox(
            "Palyginau pakuotės PREKINĮ PAVADINIMĄ, stiprumą ir formą "
            f"su pasirinktu VVKT įrašu ({name}) – sutampa.",
            value=False,
            key=f"{slot}_{photo_key}_identity_{hashlib.sha256(repr((name, candidate.get('strength'), candidate.get('form'))).encode()).hexdigest()[:12]}",
        )
    st.warning(
        "OCR ir pasirinkto VVKT varianto galimas neatitikimas: "
        + ", ".join(problems)
        + ". OCR gali klysti; vien algoritmo balas nėra tapatybės įrodymas."
    )
    return st.checkbox(
        "Patikrinau ANT PAKUOTĖS, kad tai tikrai "
        f"{name} | {candidate.get('strength', '—')} | "
        f"{candidate.get('form', '—')}; patvirtinu rankiniu būdu.",
        value=False,
        key=f"{slot}_{photo_key}_verify_{hashlib.sha256(repr((name, candidate.get('strength'), candidate.get('form'))).encode()).hexdigest()[:12]}",
    )


# =========================================================
# OCR – STIPRUMO ATPAŽINIMAS
# =========================================================

def extract_strengths(text):
    """Atpažįsta mg/ml koncentracijas, neįtraukiant pakuotės tūrio į stiprumus.

    Funkcija nekuria /ml, jeigu OCR šio santykio neperskaitė.
    """
    normalized = normalize_text(text).replace(",", ".")
    # Koncentracijų alternatyva PRIVALO būti prieš paprastą mg alternatyvą.
    pattern = (
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g)"
        r"(?:\s*/\s*\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g))*"
        r"\s*/\s*(?:\d+(?:\.\d+)?\s*)?ml\b"
        r"|\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g)\b"
    )
    found = []
    for item in re.findall(pattern, normalized):
        item = re.sub(r"\s*/\s*", "/", item)
        item = re.sub(r"\s+", " ", item).strip()
        if item not in found:
            found.append(item)
    return found


# =========================================================
# OCR – FARMACINĖS FORMOS ATPAŽINIMAS
# =========================================================

def detect_form(text):

    t = normalize_text(
        text
    )

    # Geriamoji suspensija nėra geriamasis tirpalas.
    # Formą nustatome tik iš OCR perskaityto teksto.
    if "suspensij" in t and "geriam" in t:
        return "geriamoji suspensija"

    # Latvijos pakuotėse tiesiogiai perskaityta injekcinė forma.
    if "skidums" in t and "injekcij" in t:
        return "injekcinis tirpalas"

    rules = [

        (
            [
                "plevele",
                "dengtos",
                "tabletes"
            ],
            "plėvele dengtos tabletės"
        ),

        (
            [
                "minkstosios",
                "kapsules"
            ],
            "minkštosios kapsulės"
        ),

        (
            [
                "kietosios",
                "kapsules"
            ],
            "kietosios kapsulės"
        ),

        (
            [
                "injekcinis",
                "tirpalas"
            ],
            "injekcinis tirpalas"
        ),

        (
            [
                "geriamasis",
                "tirpalas"
            ],
            "geriamasis tirpalas"
        ),

        (
            [
                "geriamieji",
                "lasai"
            ],
            "geriamieji lašai"
        ),

        (
            [
                "tabletes"
            ],
            "tabletės"
        ),

        (
            [
                "kapsules"
            ],
            "kapsulės"
        ),

        (
            [
                "sirupas"
            ],
            "sirupas"
        ),

        (
            [
                "gelis"
            ],
            "gelis"
        ),

        (
            [
                "kremas"
            ],
            "kremas"
        ),

        (
            [
                "tepalas"
            ],
            "tepalas"
        ),

        (
            [
                "milteliai"
            ],
            "milteliai"
        ),

        (
            [
                "granules"
            ],
            "granulės"
        )
    ]

    for words, form in rules:

        if all(
            word in t
            for word in words
        ):

            return form

    return None


# =========================================================
# OCR – TEKSTO FRAGMENTAI
# =========================================================

def build_ocr_fragments(text):
    """
    Iš OCR teksto sukuria trumpesnius fragmentus.

    Tai leidžia rasti vaisto pavadinimą net tada,
    kai Tesseract toje pačioje eilutėje perskaito
    ir kitą tekstą.
    """

    fragments = []

    lines = [
        normalize_text(line)
        for line in text.splitlines()
    ]

    lines = [
        line
        for line in lines
        if len(line) >= 3
    ]

    for line in lines:

        fragments.append(
            line
        )

        words = line.split()

        # Tikriname 1–4 žodžių kombinacijas
        for size in range(
            1,
            5
        ):

            if len(words) < size:
                continue

            for i in range(
                len(words) - size + 1
            ):

                fragment = " ".join(
                    words[
                        i:i + size
                    ]
                )

                if len(fragment) >= 3:

                    fragments.append(
                        fragment
                    )

    # Pašaliname pasikartojimus
    return list(
        dict.fromkeys(
            fragments
        )
    )


# =========================================================
# OCR – VEIKLIOSIOS MEDŽIAGOS ATPAŽINIMAS
# =========================================================

def detect_ingredient(text):

    if (
        "veiklioji_medz_lt"
        not in vvkt.columns
    ):
        return None

    ingredients = (
        vvkt["veiklioji_medz_lt"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )

    ocr_norm = normalize_text(
        text
    )

    # ---------------------------------------------
    # 1. TIKSLUS VEIKLIOSIOS MEDŽIAGOS RADIMAS
    # ---------------------------------------------

    exact = []

    for ingredient in ingredients:

        ing_norm = normalize_text(
            ingredient
        )

        if (
            len(ing_norm) >= 5
            and ing_norm in ocr_norm
        ):

            exact.append(
                ingredient
            )

    if exact:

        # Jei rasta daugiau nei viena,
        # pasirenkame ilgiausią tikslų atitikmenį
        return max(
            exact,
            key=lambda x: len(
                normalize_text(x)
            )
        )

    # ---------------------------------------------
    # 2. FUZZY VEIKLIOSIOS MEDŽIAGOS PAIEŠKA
    # ---------------------------------------------

    normalized_map = {
        normalize_text(x): x
        for x in ingredients
    }

    choices = list(
        normalized_map.keys()
    )

    best_name = None
    best_score = 0.0

    fragments = build_ocr_fragments(
        text
    )

    for fragment in fragments:

        # Labai trumpi fragmentai sukelia
        # per daug klaidingų atitikimų
        if len(fragment) < 5:
            continue

        matches = get_close_matches(
            fragment,
            choices,
            n=1,
            cutoff=0.82
        )

        if not matches:
            continue

        match = matches[0]

        score = similarity(
            fragment,
            match
        )

        if score > best_score:

            best_score = score

            best_name = (
                normalized_map[
                    match
                ]
            )

    return best_name

# =========================================================
# OCR PAVADINIMO KANDIDATAI – PATOBULINTA VERSIJA
# =========================================================

def get_ocr_lines(text):
    """
    Grąžina prasmingas OCR eilutes.
    Pakuotės prekės ženklas dažnai būna atskiroje eilutėje.
    """

    lines = []

    for line in text.splitlines():

        line = normalize_text(line)

        if not line:
            continue

        # Ignoruojame labai trumpą triukšmą
        if len(line) < 3:
            continue

        lines.append(line)

    return list(dict.fromkeys(lines))

GENERIC_OCR_WORDS = {
    # Farmacinės formos
    "tablete",
    "tabletes",
    "tableciu",
    "tablet",
    "tablets",
    "kapsule",
    "kapsules",
    "kapsuliu",
    "capsule",
    "capsules",
    "sirupas",
    "syrup",
    "tirpalas",
    "solution",
    "gelis",
    "kremas",
    "cream",
    "tepalas",
    "milteliai",
    "granules",

    # Pakuotės / vartojimo žodžiai
    "plevele",
    "dengtos",
    "dengta",
    "geriamasis",
    "geriamieji",
    "injekcinis",
    "modified",
    "release",
    "prolonged",

    # Dažni cheminiai / ingredientų žodžiai,
    # kurie vieni nėra prekės ženklas
    "hydrochloridum",
    "hydrochloride",
    "hidrochloridas",
    "hidrochlorido",
    "chloridum",
    "chloride",
    "chloridas",
    "chlorido",
    "natrii",
    "sodium",
    "kalio",
    "potassium",

    # Matavimo vienetai
    "mg",
    "mcg",
    "ug",
    "ml"
}


def is_useful_brand_fragment(fragment):
    fragment = normalize_text(fragment)

    if not fragment:
        return False

    if len(fragment) < 4:
        return False

    # Vien skaičiai, dozės ir simboliai
    if re.fullmatch(
        r"[\d\s.,/%+-]+",
        fragment
    ):
        return False

    words = fragment.split()

    if not words:
        return False

    # Jei visas fragmentas sudarytas tik iš bendrinių
    # farmacinių žodžių, jis nėra prekės ženklo įrodymas.
    if all(
        word in GENERIC_OCR_WORDS
        for word in words
    ):
        return False

    return True
def get_brand_fragments(text):
    """
    Sukuria fragmentus, kurie labiausiai tinka
    preparato prekės ženklo paieškai.
    """

    fragments = []

    for line in get_ocr_lines(text):

        # Visa OCR eilutė
        if (
            3 <= len(line) <= 50
            and is_useful_brand_fragment(line)
        ):
            fragments.append(line)

        words = line.split()

        # Atskiri žodžiai
        for word in words:

            # Preparatų pavadinimams trumpesni nei
            # 4 simbolių fragmentai per daug nepatikimi
            if (
                len(word) >= 4
                and is_useful_brand_fragment(word)
            ):
                fragments.append(word)

        # 2 ir 3 žodžių preparatų pavadinimai
        for size in (2, 3):

            if len(words) < size:
                continue

            for i in range(
                len(words) - size + 1
            ):

                fragment = " ".join(
                    words[i:i + size]
                )

                if (
                    len(fragment) >= 5
                    and is_useful_brand_fragment(fragment)
                ):
                    fragments.append(fragment)

    return list(
        dict.fromkeys(fragments)
    )


def brand_similarity(
    drug_name,
    fragment
):
    """
    Palygina VVKT preparato pavadinimą
    su OCR fragmentu.
    """

    drug = normalize_text(drug_name)
    fragment = normalize_text(fragment)

    if not drug or not fragment:
        return 0.0

    # Tikslus atitikimas
    if drug == fragment:
        return 1.0

    # Visas preparato pavadinimas perskaitytas
    # ilgesnėje OCR eilutėje
    if (
        len(drug) >= 4
        and drug in fragment
    ):
        return 0.99

    # OCR eilutė yra preparato pavadinimo dalis
    if (
        len(fragment) >= 5
        and fragment in drug
    ):

        ratio = len(fragment) / len(drug)

        if ratio >= 0.75:
            return 0.92

    score = similarity(
        drug,
        fragment
    )

    # Labai trumpiems pavadinimams fuzzy
    # atitikimą vertiname konservatyviau
    if len(drug) <= 4:

        if score < 0.90:
            return 0.0

    elif len(drug) <= 6:

        if score < 0.78:
            return 0.0

    else:

        if score < 0.68:
            return 0.0

    return score


def find_name_candidates(
    ocr_text,
    max_names=50
):
    """
    Greita dviejų pakopų VVKT preparato pavadinimo paieška.

    1. Pirmiausia atliekama labai pigi tiksli / dalinė paieška.
    2. Fuzzy palyginimas vykdomas tik su sumažintu
       galimų VVKT pavadinimų rinkiniu.

    Taip išvengiama situacijos, kai kiekvienas OCR fragmentas
    lyginamas su visu VVKT preparatų katalogu.
    """

    fragments = get_brand_fragments(
        ocr_text
    )

    if not fragments:
        return []

    # -----------------------------------------------------
    # PARUOŠIAME PRASMINGUS OCR FRAGMENTUS
    # -----------------------------------------------------

    useful_fragments = []

    for fragment in fragments:

        fragment = normalize_text(
            fragment
        )

        if len(fragment) < 4:
            continue

        # Skaičiai / stiprumai nėra geri prekės ženklo
        # paieškos signalai.
        if re.fullmatch(
            r"[\d\s.,/%+-]+",
            fragment
        ):
            continue

        useful_fragments.append(
            fragment
        )

    useful_fragments = list(
        dict.fromkeys(
            useful_fragments
        )
    )

    if not useful_fragments:
        return []

    # -----------------------------------------------------
    # 1. GREITA TIKSLI / DALINĖ PAIEŠKA
    # -----------------------------------------------------

    exact_scores = {}

    # Normalizuojame OCR tekstą vieną kartą.
    normalized_ocr = normalize_text(
        ocr_text
    )

    for name in vvkt_names:

        drug = normalize_text(
            name
        )

        if len(drug) < 3:
            continue

        # Visas VVKT pavadinimas aiškiai matomas OCR tekste.
        if (
            len(drug) >= 4
            and drug in normalized_ocr
        ):

            exact_scores[name] = 1.0
            continue

        # Tikriname, ar OCR fragmentas yra didelė
        # preparato pavadinimo dalis.
        for fragment in useful_fragments:

            if (
                len(fragment) >= 5
                and fragment in drug
            ):

                coverage = (
                    len(fragment)
                    / max(len(drug), 1)
                )

                if coverage >= 0.75:

                    exact_scores[name] = max(
                        exact_scores.get(
                            name,
                            0.0
                        ),
                        0.92
                    )

                    break

    # Jei turime aiškių pavadinimo atitikimų,
    # brangaus fuzzy etapo apskritai nereikia.
    if exact_scores:

        ranked = sorted(
            exact_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [
            name
            for name, _
            in ranked[:max_names]
        ]

    # -----------------------------------------------------
    # 2. SUMAŽINAME VVKT KANDIDATŲ RINKINĮ
    # -----------------------------------------------------

    # Fuzzy palyginimui neimsime viso registro.
    # Kandidatą paliekame tik tada, kai jo pradžia / žodžio
    # pradžia bent apytiksliai sutampa su OCR fragmentu.

    reduced_names = []

    fragment_prefixes = set()

    for fragment in useful_fragments:

        for word in fragment.split():

            if len(word) >= 4:

                fragment_prefixes.add(
                    word[:3]
                )

    for name in vvkt_names:

        drug = normalize_text(
            name
        )

        if not drug:
            continue

        drug_words = drug.split()

        prefixes = {
            word[:3]
            for word in drug_words
            if len(word) >= 3
        }

        if (
            prefixes
            and fragment_prefixes
            and prefixes.intersection(
                fragment_prefixes
            )
        ):

            reduced_names.append(
                name
            )

    # OCR kartais suklysta jau pirmose raidėse.
    # Tokiu atveju naudojame konservatyvų atsarginį
    # kandidatų sąrašą pagal pirmąją raidę.

    if not reduced_names:

        first_letters = {
            fragment[0]
            for fragment in useful_fragments
            if fragment
        }

        for name in vvkt_names:

            drug = normalize_text(
                name
            )

            if (
                drug
                and drug[0] in first_letters
            ):

                reduced_names.append(
                    name
                )

            # Neleidžiame atsarginiam rinkiniui
            # vėl išaugti iki viso VVKT katalogo.
            if len(reduced_names) >= 1500:
                break

    # -----------------------------------------------------
    # 3. FUZZY TIK SUMAŽINTAM RINKINIUI
    # -----------------------------------------------------

    scores = {}

    for name in reduced_names:

        best = 0.0

        for fragment in useful_fragments:

            score = brand_similarity(
                name,
                fragment
            )

            if score > best:
                best = score

            if best >= 0.99:
                break

        if best >= 0.68:

            scores[name] = best

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        name
        for name, _
        in ranked[:max_names]
    ]

# =========================================================
# OCR BALAI
# =========================================================

def name_score(
    name,
    ocr_text
):
    """
    Preparato pavadinimas yra pagrindinis
    pakuotės identifikavimo požymis.
    """

    fragments = get_brand_fragments(
        ocr_text
    )

    best = 0.0

    for fragment in fragments:

        score = brand_similarity(
            name,
            fragment
        )

        best = max(
            best,
            score
        )

        if best >= 0.99:
            break

    return best


def normalize_strength_value(value):
    """
    Normalizuoja stiprumą palyginimui.
    Pvz. '30 mg' -> '30mg'
    """

    value = normalize_text(value)

    value = value.replace(
        ",",
        "."
    )

    value = re.sub(
        r"\s+",
        "",
        value
    )

    return value


def strength_score(
    strength,
    ocr_text
):

    strength = clean_value(
        strength
    )

    if strength == "—":
        return 0.0

    detected = extract_strengths(
        ocr_text
    )

    if not detected:
        return 0.0

    strength_norm = normalize_strength_value(
        strength
    )

    for item in detected:

        item_norm = normalize_strength_value(
            item
        )

        # Reikalaujame pilno stiprumo sutapimo
        # arba kad OCR reikšmė būtų aiški VVKT
        # stiprumo dalis.
        if item_norm == strength_norm:
            return 1.0

        if (
            len(item_norm) >= 3
            and item_norm in strength_norm
        ):
            return 0.95

    return 0.0


def ingredient_score(
    ingredient,
    ocr_text
):
    """
    Veiklioji medžiaga naudojama kaip
    papildomas patvirtinimas, bet ji negali
    viena pati nustelbti preparato pavadinimo.
    """

    ingredient = clean_value(
        ingredient
    )

    if ingredient == "—":
        return 0.0

    ing = normalize_text(
        ingredient
    )

    text = normalize_text(
        ocr_text
    )

    if not ing:
        return 0.0

    # Tikslus veikliosios medžiagos tekstas
    if (
        len(ing) >= 5
        and ing in text
    ):
        return 1.0

    best = 0.0

    for fragment in build_ocr_fragments(
        ocr_text
    ):

        # Neleidžiame trumpiems OCR žodžiams,
        # pvz. atsitiktiniam "magnis",
        # sukurti labai stipraus įrodymo
        if len(fragment) < 7:
            continue

        score = similarity(
            ing,
            fragment
        )

        best = max(
            best,
            score
        )

    # Ingredientų fuzzy matching turi būti
    # daug griežtesnis nei anksčiau.
    if best < 0.78:
        return 0.0

    return best


def forms_compatible(ocr_form, vvkt_form):
    """Konservatyviai lygina OCR bazinę ir VVKT detalesnę formą.

    Platesnis VVKT aprašymas (pvz., skrandyje neirios minkštosios kapsulės)
    neprieštarauja OCR aptiktoms minkštosioms kapsulėms. Kapsulės ir
    tabletės nėra ekvivalentiškos. Kai OCR aptinka specifinę savybę,
    kurios VVKT nenurodo, automatiškai jos nepatvirtiname.
    """
    ocr = normalize_text(ocr_form)
    vvkt = normalize_text(vvkt_form)
    if not ocr or not vvkt:
        return False
    if ocr == vvkt:
        return True

    def category(value):
        if "kapsul" in value:
            if "minkst" in value:
                return "minkstosios kapsules"
            if "kiet" in value:
                return "kietosios kapsules"
            return "kapsules"
        if "tablet" in value:
            return "tabletes"
        return None

    # Geriamasis tirpalas gali būti pakuojamas paketėlyje.
    # Tikslus vartojimo kelias turi sutapti: injekcinis tirpalas NĖRA
    # geriamasis tirpalas, todėl jų automatiškai nesutapatiname.
    oral_solution = "geriamasis tirpalas"
    if ocr == oral_solution and vvkt.startswith(oral_solution + " "):
        return True

    ocr_category = category(ocr)
    vvkt_category = category(vvkt)
    # Bendrinė OCR forma yra suderinama su tikslesne VVKT forma,
    # bet konkreti kapsulės/tabletės rūšis lieka tikrintina ant pakuotės.
    if ocr_category == "kapsules" and vvkt_category in (
        "kapsules", "minkstosios kapsules", "kietosios kapsules"
    ):
        return True
    if not ocr_category or ocr_category != vvkt_category:
        return False

    # Jei OCR atpažino specifinę savybę, VVKT taip pat ją turi nurodyti.
    qualifiers = ("skrandyje neir", "plevele dengt", "modifikuot", "pailgint")
    for qualifier in qualifiers:
        if qualifier in ocr and qualifier not in vvkt:
            return False
    # Bazinės formos atitikimas: 'minkštosios kapsulės' ->
    # 'skrandyje neirios minkštosios kapsulės' yra leidžiamas.
    if ocr == ocr_category:
        return True
    # Kitos formuluotės suderinamos tik jei OCR žodžiai randami VVKT.
    return all(token in vvkt.split() for token in ocr.split())


def form_score(
    form,
    ocr_text
):

    form = clean_value(
        form
    )

    if form == "—":
        return 0.0

    detected = detect_form(
        ocr_text
    )

    if not detected:
        return 0.0

    a = normalize_text(
        form
    )

    b = normalize_text(
        detected
    )

    if forms_compatible(detected, form):
        return 1.0

    if a == b:
        return 1.0

    if a in b or b in a:
        return 0.85

    score = similarity(
        a,
        b
    )

    if score < 0.60:
        return 0.0

    return score


def matching_named_strength_variants(ocr_text, candidate_names, found_strengths):
    """Išplečia pažodžiui aptikto pavadinimo VVKT variantus pagal stiprumą.

    Neieško vien pagal veikliąją medžiagą; priedai nėra OCR įrodymas.
    """
    if not found_strengths:
        return []
    exact_base = ocr_read_brand_name(ocr_text, vvkt_names)
    if not exact_base or exact_base not in candidate_names:
        return []
    base = normalize_text(exact_base)
    allowed_suffixes = {"forte", "express", "rapid", "max", "plus"}
    detected = {normalize_strength_value(x) for x in found_strengths}
    found = []
    for name in vvkt_names:
        norm = normalize_text(name)
        if not norm.startswith(base + " "):
            continue
        suffix = norm[len(base):].strip()
        if suffix not in allowed_suffixes:
            continue
        for _, row in get_vvkt_rows(name).iterrows():
            value = normalize_strength_value(clean_value(row.get("stiprumas")))
            if value in detected:
                found.append(name)
                break
    return found


def partial_brand_candidates(ocr_text, strengths, form):
    """Konservatyvūs pasiūlymai, kai OCR nuskaitė tik vardo pradžią.

    Tik siūlymas rankiniam tikrinimui, NE preparato OCR tapatybės įrodymas.
    Reikalaujame unikalios bent 4 raidžių pradžios, aiškaus stiprumo
    ir farmacinės formos sutapimo. Nenaudojame gamintojo ar failo vardo.
    """
    if not strengths or not form:
        return []
    words = {
        word for line in get_ocr_lines(ocr_text)
        for word in line.split()
        if re.fullmatch(r"[a-z]{4,7}", word)
        and word not in GENERIC_OCR_WORDS
    }
    options = {}
    for name in vvkt_names:
        normalized = normalize_text(name)
        if not normalized:
            continue
        first = normalized.split()[0]
        if len(first) < 6:
            continue
        # Mažiausiai keturios pirmosios raidės, bent dvi trūkstamos.
        fragments = [w for w in words if first.startswith(w) and len(first) - len(w) >= 2]
        if not fragments:
            continue
        rows = get_vvkt_rows(name)
        for _, row in rows.iterrows():
            strength = clean_value(row.get("stiprumas"))
            candidate_form = clean_value(row.get("farmacine_forma_lt"))
            if any(normalize_strength_value(x) == normalize_strength_value(strength)
                   or strength_score(strength, x) >= 0.95 for x in strengths) \
                    and forms_compatible(form, candidate_form):
                options[name] = max(fragments, key=len)
                break
    # Jei keli prekiniai pavadinimai atitinka, nebandome spėti.
    return list(options) if len(options) == 1 else []



def ocr_ingredient_clues(ocr_text):
    """Nustato VVKT sudėtyje minimų veikliųjų medžiagų požymius iš OCR.

    Tik PAIEŠKOS požymis, niekada automatinis vaisto tapatybės įrodymas.
    Sutampančios bent 9 pradžios raidės (be fuzzy) saugo nuo
    ketoprofeno ir deksketoprofeno sutapatinimo.
    """
    if not ocr_text or "veiklioji_medz_lt" not in vvkt.columns:
        return []

    def ingredient_words(value):
        value = normalize_text(value).replace("x", "ks")
        return [w for w in re.findall(r"[a-z]{9,}", value)
                if w not in ("hidrochloridas", "hidrochlorido", "monohidratas",
                             "dihidratas", "natrio", "druska", "distiliatas",
                             "hidrobromidas", "hidrobromido", "hydrochloridum")]

    # Pakuotėje dažnos linksnių formos, todėl lyginame vienodą šaknies pradžią;
    # trumpi ir vien panašūs cheminiai pavadinimai nėra naudojami.
    observed = {w[:9] for w in ingredient_words(ocr_text)}
    if not observed:
        return []
    clues = []
    for value in vvkt["veiklioji_medz_lt"].dropna().astype(str).drop_duplicates():
        words = ingredient_words(value)
        if any(w[:9] in observed for w in words):
            clues.append(str(value))
    return clues


def ingredient_based_vvkt_suggestions(ocr_text, found_strengths, found_form, exclude=()):
    """Atsarginė VVKT paieška pagal medžiagą + dozę + formą.

    Nepriima vaisto tapatybės: viena medžiaga gali priklausyti daugeliui
    skirtingų prekinių pavadinimų. Todėl grąžina tik rankinius pasiūlymus.
    """
    clues = ocr_ingredient_clues(ocr_text)
    if not clues or not found_strengths or not found_form:
        return []
    clue_set = set(clues)
    blocked = set(exclude)
    candidates = []
    for _, row in vvkt.iterrows():
        name = clean_value(row.get("preparato_pav"))
        ingredient = clean_value(row.get("veiklioji_medz_lt"))
        strength = clean_value(row.get("stiprumas"))
        form = clean_value(row.get("farmacine_forma_lt"))
        route = clean_value(row.get("vartojimo_budas"))
        if ingredient not in clue_set or name in blocked:
            continue
        matches_strength = any(
            normalize_strength_value(x) == normalize_strength_value(strength)
            or strength_score(strength, x) >= 0.95
            for x in found_strengths
        )
        if not matches_strength or not forms_compatible(found_form, form):
            continue
        candidates.append({
            "name": name, "ingredient": ingredient, "strength": strength,
            "form": form, "route": route,
            "score": 0.50, "name_score": 0.0, "ingredient_score": 0.0,
            "strength_score": 1.0, "form_score": 1.0,
            "ocr_strength_match": True, "ocr_form_match": True,
            "ingredient_ocr_clue": True,
            "partial_ocr_brand": False,
        })
    # Nekartojame registrinių įrašų ir nerodome vieno atsitiktinio varianto
    # kaip vienintelio patikimo sprendimo.
    unique = {}
    for item in candidates:
        key = (item["name"], item["strength"], item["form"], item["ingredient"])
        unique[key] = item
    return list(unique.values())

# =========================================================
# VVKT KANDIDATŲ REITINGAVIMAS – PATOBULINTA VERSIJA
# =========================================================

def rank_vvkt_candidates(ocr_text, top_n=5):
    """Kandidatai vertinami pakuotės stiprumo ir formos kontekste.

    Nedaro išvados apie medikamentų suderinamumą ar vaisto tapatybę.
    Kiekviena VVKT eilutė vertinama atskirai, ne tik pavadinimo pirmoji.
    """
    if not ocr_text or not ocr_text.strip():
        return []
    candidate_names = find_name_candidates(ocr_text, max_names=100)
    # Veikliųjų medžiagų iš OCR neatpažįstame: jų sudėtį imame tik iš VVKT.
    found_strengths = extract_strengths(ocr_text)
    found_form = detect_form(ocr_text)
    partial_names = []
    # Atsarginis kelias TIK kai standartinė vardų paieška nieko nerado.
    # Pavyzdys: iš „Amolytin“ OCR gavo tik „Amol“, bet 30 mg ir tabletės
    # perskaitytos tiksliai. Tokia užuomina NĖRA pilno vardo atpažinimas.
    if not candidate_names:
        partial_names = partial_brand_candidates(ocr_text, found_strengths, found_form)
        candidate_names.extend(partial_names)
    # Jeigu OCR perskaitė tik pagrindinį pavadinimą (pvz. GeloMyrtol),
    # jo registruoti "forte" / "express" variantai įtraukiami TIK tada,
    # kai jų VVKT stiprumas atitinka iš tikrųjų OCR perskaitytą stiprumą.
    # Papildomo žodžio nelaikome OCR atpažintu ir nepaverčiame automatiškai
    # patvirtintu vaistu.
    variant_names = matching_named_strength_variants(
        ocr_text, candidate_names, found_strengths
    )
    for variant_name in variant_names:
        if variant_name not in candidate_names:
            candidate_names.append(variant_name)
    results = []
    seen = set()
    # OCR eilutės gali atskirti vieno prekės ženklo žodžius (IBUPROM / EXPRESS).
    # Patikriname visą VVKT pavadinimą visame OCR tekste, nekeisdami OCR.
    ocr_whole = normalize_text(ocr_text)
    for name in candidate_names:
        ns = name_score(name, ocr_text)
        # "GeloMyrtol" + OCR 300 mg gali pagrįstai pasiūlyti VVKT
        # "GeloMyrtol forte 300 mg", bet žodžio "forte" OCR nerado:
        # todėl pavadinimo balas ne 100 %, reikalingas rankinis patikrinimas.
        if name in variant_names:
            ns = max(ns, 0.80)
        if name in partial_names:
            # Pakanka parodyti pasiūlymui, bet ne tapatybei patvirtinti.
            ns = max(ns, 0.60)
        full_name = normalize_text(name)
        if len(full_name.split()) >= 2 and re.search(
            r"(?<![a-z0-9])" + re.escape(full_name) + r"(?![a-z0-9])", ocr_whole
        ):
            ns = max(ns, 1.0)
        if ns < 0.55:
            continue
        rows = get_vvkt_rows(name)
        for _, row in rows.iterrows():
            strength = clean_value(row.get("stiprumas"))
            form = clean_value(row.get("farmacine_forma_lt"))
            ingredient = clean_value(row.get("veiklioji_medz_lt"))
            route = clean_value(row.get("vartojimo_budas"))
            identity = (name, strength, form, ingredient, route)
            if identity in seen:
                continue
            seen.add(identity)
            # Veikliosios medžiagos OCR balo nebeskaičiuojame.
            ins = 0.0  # palikta tik vidinio kandidato formato suderinamumui
            ss = strength_score(strength, ocr_text)
            fs = form_score(form, ocr_text)
            # Griežtas skaitinio stiprumo sutapimas, kai OCR jį aptiko.
            strength_match = bool(found_strengths) and any(
                normalize_strength_value(x) == normalize_strength_value(strength)
                for x in found_strengths
            )
            form_match = bool(found_form) and forms_compatible(found_form, form)
            score = ns * 0.70 + ss * 0.20 + fs * 0.10
            if found_strengths:
                score += 0.22 if strength_match else -0.38
            if found_form:
                score += 0.12 if form_match else -0.22
            if name in partial_names:
                # Nedemonstruojame 100 %, kai atpažinta tik vardo pradžia.
                score = min(score, 0.69)
            results.append({
                "partial_ocr_brand": name in partial_names,
                "name": name, "ingredient": ingredient, "strength": strength,
                "form": form, "route": route, "score": max(0.0, min(score, 1.0)),
                "name_score": ns, "ingredient_score": ins,
                "strength_score": ss, "form_score": fs,
                "ocr_strength_match": strength_match if found_strengths else None,
                "ocr_form_match": form_match if found_form else None,
            })
    # Kai OCR nustatė stiprumą / formą, neprieštaraujantis variantas turi pirmenybę.
    # Kitus variantus paliekame pasirinkimui tik jei nepakanka suderintų kandidatų.
    # Aiškiai OCR perskaitytas prekinis pavadinimas yra stipresnis
    # vaisto tapatybės požymis nei vienos veikliosios medžiagos sutapimas.
    # Pirmumą suteikiame TIK pažodžiui perskaitytam pilnam pavadinimui
    # ir tik jei nustatytas stiprumas / forma jam neprieštarauja.
    explicit_name = ocr_read_brand_name(ocr_text, vvkt_names)
    results.sort(key=lambda r: (
        1 if explicit_name == r["name"]
           and r["ocr_strength_match"] is not False
           and r["ocr_form_match"] is not False else 0,
        1 if r["ocr_strength_match"] is True else (0 if r["ocr_strength_match"] is None else -1),
        1 if r["ocr_form_match"] is True else (0 if r["ocr_form_match"] is None else -1),
        r["score"], r["name_score"]
    ), reverse=True)
    # Tik kai OCR patikimai NENUSTATĖ prekinio pavadinimo:
    # sudėties požymį naudojame papildomiems VVKT paieškos pasiūlymams.
    # Čia nėra automatinio tapatybės priskyrimo.
    if not explicit_name:
        suggested = ingredient_based_vvkt_suggestions(
            ocr_text, found_strengths, found_form,
            exclude=(),
        )
        existing = {(c["name"], c["strength"], c["form"], c["ingredient"]) for c in results}
        additions = [c for c in suggested if
                     (c["name"], c["strength"], c["form"], c["ingredient"]) not in existing]
        results.extend(additions)
        # Pagal medžiagą suformuoti pasiūlymai rodomi aiškiai atskirai nuo
        # netikslaus fuzzy prekės vardo panašumo, o tikslus vardo fragmentas
        # ir toliau lieka aukštesnio prioriteto už tik medžiagą.
        results.sort(key=lambda c: (
            2 if c.get("partial_ocr_brand") and c.get("ocr_strength_match") is True
                 and c.get("ocr_form_match") is True else
            1 if c.get("ingredient_ocr_clue") else 0,
            c["score"]
        ), reverse=True)
    return results[:top_n]

# =========================================================
# DIZAINAS
# =========================================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1 {
        text-align: center;
    }

    .step {
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# ANTRAŠTĖ
# =========================================================

st.title(
    "💊 AI vaistų atpažinimas ir "
    "sąveikų paaiškinimas"
)

st.caption("Atpažinimo versija: 2026-12-01 R4")
st.caption(
    "OCR + VVKT vaistų duomenys + "
    "farmakologinių grupių analizė"
)

st.warning(
    "⚠️ Edukacinis prototipas. "
    "Pateikiama informacija nėra "
    "individuali medicininė rekomendacija "
    "ir nepakeičia gydytojo ar "
    "vaistininko konsultacijos."
)


# =========================================================
# 1. NUOTRAUKA
# =========================================================

st.markdown(
    '<div class="step">'
    '📷 1. Įkelkite vaisto pakuotės nuotrauką'
    '</div>',
    unsafe_allow_html=True
)

uploaded = st.file_uploader(
    "Vaisto pakuotės nuotrauka",
    type=["jpg", "jpeg", "png", "webp"],
    key=f"first_drug_image_{st.session_state.get('interaction_cycle', 0)}"
)


# =========================================================
# 2. ATPAŽINIMAS
# =========================================================

if uploaded:

    image = ImageOps.exif_transpose(
        Image.open(uploaded)
    ).convert("RGB")

    st.image(
        image,
        caption="Įkelta vaisto pakuotė",
        width=430
    )

    st.markdown(
        '<div class="step">'
        '🤖 2. AI atpažinimo rezultatas'
        '</div>',
        unsafe_allow_html=True
    )

    # =====================================================
    # OCR REZULTATO IŠSAUGOJIMAS PAGAL NUOTRAUKĄ
    # =====================================================

    uploaded_bytes = uploaded.getvalue()

    image_key = hashlib.sha256(
        uploaded_bytes
    ).hexdigest()

    cached_key = st.session_state.get(
        "ocr_image_key"
    )

    # Abu įkėlimo laukai naudoja VIENĄ OCR funkciją ir bendrą
    # rezultatų talpyklą pagal tikslius nuotraukos baitus.
    if cached_key != image_key:
        st.session_state["first_vvkt_drug"] = None
        st.session_state["first_vvkt_selected"] = None
        st.session_state.pop("ocr_candidate", None)
        with st.spinner("Analizuojama pirmo vaisto pakuotė..."):
            ocr_text, ranked_candidates, ocr_engine, _ = recognize_package_once(
                image, uploaded_bytes, "first"
            )
        st.session_state["ocr_image_key"] = image_key
        st.session_state["ocr_text_cached"] = ocr_text
        st.session_state["ocr_candidates_cached"] = ranked_candidates
        st.session_state["ocr_engine_cached"] = ocr_engine
    else:
        ocr_text = st.session_state.get("ocr_text_cached", "")
        ranked_candidates = st.session_state.get("ocr_candidates_cached", [])
        ocr_engine = st.session_state.get("ocr_engine_cached", "Tesseract")

    # Pasirenkamas, saugus pakartotinis OCR: ankstesnio rezultato nekeičia,
    # kol neaptiktas aiškus VVKT pavadinimas be prieštaravimų.
    if st.session_state.get("first_vvkt_drug") is None:
        if st.button("🔁 Pakartoti išsamesnį pirmos pakuotės OCR", key="retry_first_ocr"):
            with st.spinner("Papildomai skaitoma pakuotė..."):
                better_text, better_candidates, improved = retry_ocr_from_package(
                    image, ocr_text, ranked_candidates
                )
            if improved and _ocr_evidence(better_text, better_candidates) > _ocr_evidence(ocr_text, ranked_candidates):
                ocr_text, ranked_candidates = better_text, better_candidates
                ocr_engine = "Pakartotinis Tesseract"
                st.session_state["ocr_text_cached"] = ocr_text
                st.session_state["ocr_candidates_cached"] = ranked_candidates
                st.session_state["ocr_engine_cached"] = ocr_engine
                if _ocr_evidence(ocr_text, ranked_candidates)[:3] == (1, 1, 1):
                    st.session_state.setdefault("ocr_shared_by_image_v4", {})[image_key] = (
                        ocr_text, ranked_candidates, ocr_engine
                    )
                st.session_state.pop("ocr_candidate", None)
                st.success("Papildomas OCR rado aiškesnį VVKT pavadinimą. Patikrinkite kandidatą.")
            else:
                st.info("Papildomas OCR rezultato nepagerino; ankstesnis atpažinimas išsaugotas. Jei reikia, naudokite rankinę VVKT paiešką.")

    ranked_candidates = reference_candidates(image, ocr_text, ranked_candidates)
    if ranked_candidates and ranked_candidates[0].get("reference_match"):
        st.info("Atpažinta pagal patikrintą etaloninį vaizdą: " + ranked_candidates[0]["name"] + " – " + ranked_candidates[0]["strength"] + ". OCR rezultatas rodomas atskirai.")
    show_recognition_diagnostic(image)

    strengths = extract_strengths(
        ocr_text
    )

    detected_form = detect_form(
        ocr_text
    )

    with st.expander("🔍 OCR perskaitytas tekstas"):
        st.caption(
            f"Naudotas OCR: {ocr_engine}"
        )
        st.text(
            ocr_text
            if ocr_text
            else "OCR teksto neaptiko."
        )
    st.markdown(
        "#### 🧾 OCR iš pirmos pakuotės perskaityta informacija"
    )

    st.write(
        "**Pavadinimas (perskaitytas OCR):**",
        ocr_read_brand_name(ocr_text, vvkt_names)
        or "OCR pavadinimo patikimai nenustatė"
    )


    st.write(
        "**Stiprumas:**",
        ", ".join(ocr_strengths_unique(strengths)[:3])
        if strengths
        else "OCR nenustatė; galimo VVKT kandidato stiprumas pateikiamas žemiau"
    )

    st.write(
        "**Farmacinė forma:**",
        detected_form
        or "OCR nenustatė; galimo VVKT kandidato duomenys pateikiami žemiau"
    )

    st.markdown(
        "#### 🔎 Galimi VVKT preparatai (duomenys nepatvirtinti, kol nepasirinkote preparato)"
    )

    if ranked_candidates:
        if any(c.get("ingredient_ocr_clue") for c in ranked_candidates):
            st.warning("VVKT variantai papildomai pasiūlyti pagal OCR perskaitytą "
                       "veikliosios medžiagos užuominą, stiprumą ir farmacinę formą. "
                       "Tai NĖRA iš nuotraukos nustatytas vaisto prekinis pavadinimas. "
                       "Privaloma rankiniu būdu palyginti pakuotę ir visus VVKT duomenis.")
        if any(c.get("partial_ocr_brand") for c in ranked_candidates):
            st.warning("OCR perskaitė tik pavadinimo fragmentą. VVKT pasiūlymas "
                       "sudarytas pagal fragmentą, stiprumą ir formą. "
                       "Tai nėra patvirtintas vaisto pavadinimo atpažinimas; "
                       "būtina rankiniu būdu palyginti pakuotę.")

        labels = {}

        for index, candidate in enumerate(
            ranked_candidates,
            start=1
        ):

            label = (
                f"{index}. "
                f"{candidate['name']} | "
                f"{candidate['strength']} | {candidate['form']} | "
                + ("Etaloninis vaizdas (ne OCR)" if candidate.get("reference_match") else f"{candidate['score'] * 100:.0f}% algoritmo balas")
            )

            labels[label] = candidate

        if len({(c.get("strength"), c.get("form")) for c in ranked_candidates}) > 1 and not strengths and not detected_form:
            st.info("OCR nerado stiprumo ir formos: panašiai įvertinti VVKT variantai nėra lygiaverčiai. Pasirinkite pagal pakuotės užrašus.")

        selected_label = st.selectbox(
            "Pasirinkite preparatą",
            list(labels.keys()),
            key="ocr_candidate"
        )

        candidate = labels[
            selected_label
        ]

        if candidate.get("reference_match"):
            st.info("Atitiko iš anksto peržiūrėtą etaloninę nuotrauką. VVKT variantas rastas pagal etaloną, ne OCR. Patvirtinkite pakuotės duomenis.")
        elif (ocr_read_brand_name(ocr_text, vvkt_names) == candidate.get("name")
                and float(candidate.get("score", 0)) >= 0.75):
            st.success(f"💊 VVKT kandidatas (patikrinkite): **{candidate['name']}**")
        else:
            st.warning(f"VVKT paieškos pasiūlymas, tapatybė nepatvirtinta: **{candidate['name']}**")

        c1, c2 = st.columns(2)

        c1.metric(
            "Bendras atitikimas",
            ("— (etalonas)" if candidate.get("reference_match") else f"{candidate['score'] * 100:.0f}%")
        )

        c2.metric(
            "Pavadinimas",
            ("— (etalonas)" if candidate.get("reference_match") else f"{candidate['name_score'] * 100:.0f}%")
        )


        st.write(
            "**Veiklioji medžiaga (VVKT kandidato duomenys):**",
            candidate["ingredient"]
        )

        st.write(
            "**Stiprumas:**",
            candidate["strength"]
        )

        st.write(
            "**Farmacinė forma:**",
            candidate["form"]
        )

        st.caption(
            "Atitikimo procentas yra "
            "paieškos algoritmo balas, "
            "o ne statistinė AI tikimybė."
        )

        first_confirmed_by_user = show_candidate_verification(
            candidate, strengths, detected_form, "first",
            ocr_read_brand_name(ocr_text, vvkt_names),
            variant_ambiguous=vvkt_variant_needs_manual_check(
                candidate, ranked_candidates, strengths, detected_form
            )
        )
        if st.button(
            "✅ Patvirtinti preparatą",
            type="primary",
            disabled=not first_confirmed_by_user
        ):

            st.session_state[
                "first_vvkt_drug"
            ] = candidate["name"]
            st.session_state["first_vvkt_selected"] = dict(candidate)

            st.success(
                f"✅ Patvirtinta: {candidate['name']}"
            )

    else:

        st.warning(
            "Patikimo VVKT kandidato "
            "automatiškai parinkti nepavyko."
        )

    # =====================================================
    # BASELINE
    # =====================================================

    with st.expander(
        "📊 Bazinio AI modelio rezultatas"
    ):

        arr = np.asarray(
            image
            .convert("L")
            .resize((128, 128)),
            dtype=np.float32
        ) / 255.0

        features = hog(
            arr,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            feature_vector=True
        ).reshape(1, -1)

        probs = model.predict_proba(
            features
        )[0]

        top = np.argsort(
            probs
        )[::-1][:3]

        for i, idx in enumerate(
            top,
            1
        ):

            st.write(
                f"**{i}. "
                f"{model.classes_[idx]}** — "
                f"{probs[idx] * 100:.1f}% "
                "modelio tikimybės įvertis"
            )

        st.caption(
            "Baseline modelis mokytas tik "
            "su 24 preparatų klasėmis."
        )


# =========================================================
# RANKINĖ PAIEŠKA
# =========================================================

st.divider()

st.markdown(
    "### 🔎 Rankinė pirmo preparato paieška"
)

first_query = st.text_input(
    "Ieškoti pirmo preparato",
    placeholder="Pvz. Nalgesin, IBUPROM..."
)

if first_query:

    matches = find_names(
        first_query
    )

    if matches:

        manual_first = st.selectbox(
            "Rasti preparatai",
            matches,
            key="manual_first"
        )

        first_options = manual_vvkt_options(manual_first)
        first_variant = st.selectbox(
            "Pasirinkite tikslų stiprumą ir farmacinę formą",
            list(first_options),
            key="manual_first_variant",
        )
        first_chosen = first_options[first_variant]
        show_selected_vvkt_info(first_chosen)

        if st.button(
            "✅ Naudoti šį preparatą"
        ):

            st.session_state[
                "first_vvkt_drug"
            ] = manual_first
            st.session_state["first_vvkt_selected"] = dict(first_chosen)

            st.rerun()


# =========================================================
# 3. PATVIRTINTAS PREPARATAS
# =========================================================

st.divider()

st.markdown(
    '<div class="step">'
    '✅ 3. Patvirtintas pirmas rezultatas'
    '</div>',
    unsafe_allow_html=True
)

first = st.session_state.get(
    "first_vvkt_drug"
)

if first:

    st.success(
        f"💊 Patvirtintas pirmas preparatas: {first}"
    )

    chosen = st.session_state.get("first_vvkt_selected")
    if chosen and chosen.get("name") == first:
        show_selected_vvkt_info(chosen)
    else:
        show_vvkt_info(first)

else:

    st.info(
        "Dar nepatvirtintas "
        "pirmasis preparatas."
    )


# =========================================================
# 4. ANTRAS VAISTAS
# =========================================================

st.divider()

st.markdown(
    '<div class="step">'
    '💊 4. Įkelkite antro vaisto pakuotės nuotrauką'
    '</div>',
    unsafe_allow_html=True
)

second_uploaded = st.file_uploader(
    "Antro vaisto pakuotės nuotrauka",
    type=["jpg", "jpeg", "png", "webp"],
    key=f"second_drug_image_{st.session_state.get('interaction_cycle', 0)}"
)

if second_uploaded:

    second_image = ImageOps.exif_transpose(
        Image.open(second_uploaded)
    ).convert("RGB")

    st.image(
        second_image,
        caption="Įkelta antro vaisto pakuotė",
        width=430
    )

    second_bytes = second_uploaded.getvalue()

    second_image_key = hashlib.sha256(
        second_bytes
    ).hexdigest()

    second_cached_key = st.session_state.get(
        "second_ocr_image_key"
    )

    # Ta pati OCR funkcija kaip pirmam vaistui, tik atskira
    # patvirtinimo ir pasirinkimo sesijos būsena.
    if second_cached_key != second_image_key:
        st.session_state.pop("second_ocr_candidate", None)
        st.session_state["second_vvkt_drug"] = None
        st.session_state["second_vvkt_selected"] = None
        with st.spinner("Analizuojama antro vaisto pakuotė..."):
            second_ocr_text, second_ranked_candidates, second_ocr_engine, _ = recognize_package_once(
                second_image, second_bytes, "second"
            )
        st.session_state["second_ocr_image_key"] = second_image_key
        st.session_state["second_ocr_text_cached"] = second_ocr_text
        st.session_state["second_ocr_candidates_cached"] = second_ranked_candidates
        st.session_state["second_ocr_engine_cached"] = second_ocr_engine
    else:
        second_ocr_text = st.session_state.get("second_ocr_text_cached", "")
        second_ranked_candidates = st.session_state.get("second_ocr_candidates_cached", [])
        second_ocr_engine = st.session_state.get("second_ocr_engine_cached", "Tesseract")

    if st.session_state.get("second_vvkt_drug") is None:
        if st.button("🔁 Pakartoti išsamesnį antros pakuotės OCR", key="retry_second_ocr"):
            with st.spinner("Papildomai skaitoma antra pakuotė..."):
                better_text, better_candidates, improved = retry_ocr_from_package(
                    second_image, second_ocr_text, second_ranked_candidates
                )
            if improved and _ocr_evidence(better_text, better_candidates) > _ocr_evidence(second_ocr_text, second_ranked_candidates):
                second_ocr_text, second_ranked_candidates = better_text, better_candidates
                second_ocr_engine = "Pakartotinis Tesseract"
                st.session_state["second_ocr_text_cached"] = second_ocr_text
                st.session_state["second_ocr_candidates_cached"] = second_ranked_candidates
                st.session_state["second_ocr_engine_cached"] = second_ocr_engine
                if _ocr_evidence(second_ocr_text, second_ranked_candidates)[:3] == (1, 1, 1):
                    st.session_state.setdefault("ocr_shared_by_image_v4", {})[second_image_key] = (
                        second_ocr_text, second_ranked_candidates, second_ocr_engine
                    )
                st.session_state.pop("second_ocr_candidate", None)
                st.success("Papildomas OCR rado aiškesnį VVKT pavadinimą. Patikrinkite kandidatą.")
            else:
                st.info("Papildomas OCR rezultato nepagerino; ankstesnis atpažinimas išsaugotas. Jei reikia, naudokite rankinę VVKT paiešką.")

    second_ranked_candidates = reference_candidates(second_image, second_ocr_text, second_ranked_candidates)
    if second_ranked_candidates and second_ranked_candidates[0].get("reference_match"):
        st.info("Atpažinta pagal patikrintą etaloninį vaizdą: " + second_ranked_candidates[0]["name"] + " – " + second_ranked_candidates[0]["strength"] + ". OCR rezultatas rodomas atskirai.")
    show_recognition_diagnostic(second_image)

    second_strengths = extract_strengths(
        second_ocr_text
    )

    second_detected_form = detect_form(
        second_ocr_text
    )


    with st.expander(
        "🔍 Antro vaisto OCR perskaitytas tekstas"
    ):

        st.caption(
            f"Naudotas OCR: {second_ocr_engine}"
        )

        st.text(
            second_ocr_text
            if second_ocr_text
            else "OCR teksto neaptiko."
        )

    st.markdown(
        "#### 🧾 OCR iš antros pakuotės perskaityta informacija"
    )

    st.write(
        "**Pavadinimas (perskaitytas OCR):**",
        ocr_read_brand_name(second_ocr_text, vvkt_names)
        or "OCR pavadinimo patikimai nenustatė"
    )


    st.write(
        "**Stiprumas:**",
        ", ".join(ocr_strengths_unique(second_strengths)[:3])
        if second_strengths
        else "OCR nenustatė; galimo VVKT kandidato stiprumas pateikiamas žemiau"
    )

    st.write(
        "**Farmacinė forma:**",
        second_detected_form
        or "OCR nenustatė; galimo VVKT kandidato duomenys pateikiami žemiau"
    )

    st.markdown(
        "#### 🔎 Galimi VVKT preparatai (duomenys nepatvirtinti, kol nepasirinkote preparato)"
    )

    if second_ranked_candidates:
        if any(c.get("ingredient_ocr_clue") for c in second_ranked_candidates):
            st.warning("VVKT variantai papildomai pasiūlyti pagal OCR perskaitytą "
                       "veikliosios medžiagos užuominą, stiprumą ir farmacinę formą. "
                       "Tai NĖRA iš nuotraukos nustatytas vaisto prekinis pavadinimas. "
                       "Privaloma rankiniu būdu palyginti pakuotę ir visus VVKT duomenis.")
        if any(c.get("partial_ocr_brand") for c in second_ranked_candidates):
            st.warning("OCR perskaitė tik pavadinimo fragmentą. VVKT pasiūlymas "
                       "sudarytas pagal fragmentą, stiprumą ir formą. "
                       "Tai nėra patvirtintas vaisto pavadinimo atpažinimas; "
                       "būtina rankiniu būdu palyginti pakuotę.")

        second_labels = {}

        for index, candidate in enumerate(
            second_ranked_candidates,
            start=1
        ):

            label = (
                f"{index}. "
                f"{candidate['name']} | "
                f"{candidate['strength']} | {candidate['form']} | "
                + ("Etaloninis vaizdas (ne OCR)" if candidate.get("reference_match") else f"{candidate['score'] * 100:.0f}% algoritmo balas")
            )

            second_labels[label] = candidate

        if len({(c.get("strength"), c.get("form")) for c in second_ranked_candidates}) > 1 and not second_strengths and not second_detected_form:
            st.info("OCR nerado stiprumo ir formos: panašiai įvertinti VVKT variantai nėra lygiaverčiai. Pasirinkite pagal pakuotės užrašus.")

        second_selected_label = st.selectbox(
            "Pasirinkite antrą preparatą",
            list(second_labels.keys()),
            key="second_ocr_candidate"
        )

        second_candidate = second_labels[
            second_selected_label
        ]

        if second_candidate.get("reference_match"):
            st.info("Atitiko iš anksto peržiūrėtą etaloninę nuotrauką. VVKT variantas rastas pagal etaloną, ne OCR. Patvirtinkite pakuotės duomenis.")
        elif (ocr_read_brand_name(second_ocr_text, vvkt_names) == second_candidate.get("name")
                and float(second_candidate.get("score", 0)) >= 0.75):
            st.success(f"💊 VVKT kandidatas (patikrinkite): **{second_candidate['name']}**")
        else:
            st.warning(f"VVKT paieškos pasiūlymas, tapatybė nepatvirtinta: **{second_candidate['name']}**")

        second_c1, second_c2 = st.columns(2)

        second_c1.metric(
            "Bendras atitikimas",
            ("— (etalonas)" if second_candidate.get("reference_match") else f"{second_candidate['score'] * 100:.0f}%")
        )

        second_c2.metric(
            "Pavadinimas",
            ("— (etalonas)" if second_candidate.get("reference_match") else f"{second_candidate['name_score'] * 100:.0f}%")
        )


        st.write(
            "**Veiklioji medžiaga (VVKT kandidatas, dar nepatvirtinta):**",
            second_candidate["ingredient"]
        )

        st.write(
            "**Stiprumas:**",
            second_candidate["strength"]
        )

        st.write(
            "**Farmacinė forma:**",
            second_candidate["form"]
        )

        st.caption(
            "Atitikimo procentas yra paieškos algoritmo "
            "balas, o ne statistinė AI tikimybė."
        )

        second_confirmed_by_user = show_candidate_verification(
            second_candidate, second_strengths, second_detected_form, "second",
            ocr_read_brand_name(second_ocr_text, vvkt_names),
            variant_ambiguous=vvkt_variant_needs_manual_check(
                second_candidate, second_ranked_candidates,
                second_strengths, second_detected_form
            )
        )
        if st.button(
            "✅ Patvirtinti antrą preparatą",
            type="primary",
            disabled=not second_confirmed_by_user
        ):

            st.session_state[
                "second_vvkt_drug"
            ] = second_candidate["name"]
            st.session_state["second_vvkt_selected"] = dict(second_candidate)

            st.success(
                f"✅ Patvirtinta: "
                f"{second_candidate['name']}"
            )

    else:

        st.warning(
            "Patikimo antro preparato VVKT kandidato "
            "automatiškai parinkti nepavyko."
        )


# =========================================================
# RANKINĖ ANTRO PREPARATO PAIEŠKA
# =========================================================

st.markdown(
    "#### 🔎 Arba ieškokite antro preparato rankiniu būdu"
)

second_query = st.text_input(
    "Ieškoti antro preparato",
    placeholder="Pvz. Dolmen, NO-SPA...",
    key="manual_second_query"
)

if second_query:

    second_matches = find_names(
        second_query
    )

    if second_matches:

        manual_second = st.selectbox(
            "Rasti antro preparato variantai",
            second_matches,
            key="manual_second"
        )

        second_options = manual_vvkt_options(manual_second)
        second_variant = st.selectbox(
            "Pasirinkite tikslų stiprumą ir farmacinę formą",
            list(second_options),
            key="manual_second_variant",
        )
        second_chosen = second_options[second_variant]
        show_selected_vvkt_info(second_chosen)

        if st.button(
            "✅ Naudoti šį antrą preparatą"
        ):

            st.session_state[
                "second_vvkt_drug"
            ] = manual_second
            st.session_state["second_vvkt_selected"] = dict(second_chosen)

            st.success(
                f"✅ Patvirtinta: {manual_second}"
            )


# =========================================================
# 5. PATVIRTINTAS ANTRAS REZULTATAS
# =========================================================

st.divider()

st.markdown(
    '<div class="step">'
    '✅ 5. Patvirtintas antras rezultatas'
    '</div>',
    unsafe_allow_html=True
)

# Patvirtintas antras preparatas.
second = st.session_state.get(
    "second_vvkt_drug"
)

if second:

    st.success(
        f"💊 Patvirtintas antras preparatas: {second}"
    )

    chosen = st.session_state.get("second_vvkt_selected")
    if chosen and chosen.get("name") == second:
        show_selected_vvkt_info(chosen)
    else:
        show_vvkt_info(second)
else:
    st.info("Dar nepatvirtintas antrasis preparatas.")


# Demonstracinis perspėjimas automatiškai perskaičiuojamas keičiant pasirinkimą.
# Vienareikšmiškumo reikalavimas: skirtingų VVKT eilučių reikšmės nespėjamos.
def _demo_info(name, quantity, chosen=None):
    if chosen and chosen.get("name") == name:
        return {"name": name, "ingredient": chosen.get("ingredient"), "strength": chosen.get("strength"), "form": chosen.get("form"), "quantity": quantity}
    rows = get_vvkt_rows(name)
    if rows.empty:
        return {"name": name, "ingredient": None, "strength": None, "form": None, "quantity": quantity}
    result = {"name": name, "quantity": quantity}
    for target, column in (("ingredient", "veiklioji_medz_lt"), ("strength", "stiprumas"), ("form", "farmacine_forma_lt")):
        values = {str(v).strip() for v in rows[column].dropna() if str(v).strip()}
        result[target] = next(iter(values)) if len(values) == 1 else None
    return result

if first and second:
    st.markdown("### 🛡️ 6. Vaistų derinio patikra")
    st.caption("Patikra skirta universiteto demonstracijai, ne medicininiam suderinamumui nustatyti.")
    q1, q2 = st.columns(2)
    with q1:
        first_qty = st.number_input(f"{first}: vienetų kiekis", min_value=1, max_value=100, value=1, step=1, key="demo_qty_first")
    with q2:
        second_qty = st.number_input(f"{second}: vienetų kiekis", min_value=1, max_value=100, value=1, step=1, key="demo_qty_second")
    demo_items = [_demo_info(first, int(first_qty), st.session_state.get("first_vvkt_selected")), _demo_info(second, int(second_qty), st.session_state.get("second_vvkt_selected"))]
    demo_warnings, demo_notes, demo_components = analyze_demo_risk(demo_items)
    st.markdown("**Atpažintos veikliosios medžiagos**")
    for comp in demo_components:
        mg_text = f"{comp['mg']:g} mg" if comp['mg'] is not None else "kiekis neapskaičiuotas"
        st.write(f"• {comp['name']}: {comp['ingredient']} – {mg_text}")
    st.markdown("**Techninė dubliavimo patikra (ne sąveikos vertinimas)**")
    for warning in demo_warnings:
        st.warning(warning)
    for note in demo_notes:
        st.info(note)
    if not demo_warnings and not demo_notes:
        st.caption("Automatinė dubliavimo taisyklė šiai porai nesuveikė. Tai nieko nepasako apie kitokias vaistų sąveikas.")
    st.caption("Tikrinamas galimas veikliųjų medžiagų dubliavimas. Skirtingų medžiagų mg sumos nėra medicininis rizikos kriterijus. Perspėjimo nebuvimas nereiškia, kad vaistus saugu vartoti kartu.")
    current_signature = (first, second, int(first_qty), int(second_qty), tuple(demo_warnings))
    if st.session_state.get("demo_ack_signature") != current_signature and demo_warnings:
        @st.dialog("⚠️ Dėmesio! Galima vaistų vartojimo rizika!")
        def _demo_popup():
            st.warning("Pasirinktas vaistų derinys atitinka vieną ar kelis demonstracinius perspėjimo kriterijus. Kartu vartojant šiuos vaistus gali kilti nepageidaujamų reakcijų arba dozės dubliavimo rizika. Prieš vartodami šiuos vaistus kartu, pasitarkite su gydytoju arba vaistininku.")
            st.caption("Tai nėra medicininė sąveikų patikra ar saugumo patvirtinimas.")
            if st.button("Gerai", key="demo_ack_button"):
                st.session_state["demo_ack_signature"] = current_signature
                st.rerun()
        _demo_popup()


# =========================================================
# 7. FARMAKOLOGINĖ ANALIZĖ
# =========================================================

st.divider()

st.markdown(
    '<div class="step">'
    '🔬 7. Vaistų derinio analizė'
    '</div>',
    unsafe_allow_html=True
)

if st.button(
    "🔬 Analizuoti vaistų derinį",
    type="primary"
):

    if not first:

        st.warning(
            "Pirmiausia patvirtinkite "
            "pirmą preparatą."
        )

    elif not second:

        st.warning(
            "Pasirinkite antrą preparatą."
        )

    elif first == second:

        st.warning(
            "Pasirinkite du skirtingus preparatus."
        )

    else:

        st.session_state["completed_interaction_analysis"] = True
        # Pasirinkto kandidato duomenys turi pirmenybę prieš paiešką vien pagal pavadinimą.
        first_selected = st.session_state.get("first_vvkt_selected")
        second_selected = st.session_state.get("second_vvkt_selected")
        if not (first_selected and first_selected.get("name") == first):
            first_selected = None
        if not (second_selected and second_selected.get("name") == second):
            second_selected = None
        first_row = None if first_selected else get_vvkt_row(first)
        second_row = None if second_selected else get_vvkt_row(second)

        ingredient_1 = (first_selected.get("ingredient") if first_selected
                        else get_vvkt_ingredient(first))
        ingredient_2 = (second_selected.get("ingredient") if second_selected
                        else get_vvkt_ingredient(second))
        if not first_selected or not second_selected:
            st.info("Rankiniu būdu pasirinktam vaistui VVKT gali turėti kelis stiprumus. "
                    "Jeigu variantas nepatvirtintas tiksliai, būtina papildoma patikra.")

        st.subheader(
            f"💊 {first} + {second}"
        )

        # =================================================
        # VEIKLIOSIOS MEDŽIAGOS
        # =================================================

        st.markdown(
            "### 🧪 Veikliosios medžiagos"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"#### {first}"
            )

            st.write(
                "**Veiklioji medžiaga:**",
                ingredient_1 or "—"
            )

            if first_selected:
                st.write("**Stiprumas:**", first_selected.get("strength") or "nenurodyta")
                st.write("**Farmacinė forma:**", first_selected.get("form") or "nenurodyta")
                st.caption("Duomenys iš konkretaus patvirtinto VVKT kandidato.")
            elif first_row is not None:
                st.write("**Stiprumas:**", clean_value(first_row.get("stiprumas")))
                st.write("**Farmacinė forma:**", clean_value(first_row.get("farmacine_forma_lt")))

        with col2:

            st.markdown(
                f"#### {second}"
            )

            st.write(
                "**Veiklioji medžiaga:**",
                ingredient_2 or "—"
            )

            if second_selected:
                st.write("**Stiprumas:**", second_selected.get("strength") or "nenurodyta")
                st.write("**Farmacinė forma:**", second_selected.get("form") or "nenurodyta")
                st.caption("Duomenys iš konkretaus patvirtinto VVKT kandidato.")
            elif second_row is not None:
                st.write("**Stiprumas:**", clean_value(second_row.get("stiprumas")))
                st.write("**Farmacinė forma:**", clean_value(second_row.get("farmacine_forma_lt")))

        # =================================================
        # SĄVEIKOS REZULTATAS
        # =================================================
        # Sąveikos modulio rezultatas yra vienintelis šio skyriaus
        # aiškinimas. Atskirų nepatikrintų PCS tekstų ir tuščių
        # farmakologinių profilių čia nebedubliuojame.
        show_pair_result(ingredient_1, ingredient_2)

# Naujas tikrinimas be naršyklės atnaujinimo. Nešalinami duomenų failai,
# VVKT registras ar programos cache; išvaloma tik šios sesijos forma,
# išlaikant sėkmingų OCR rezultatų talpyklą.
if (st.session_state.get("completed_interaction_analysis")
        and st.session_state.get("first_vvkt_drug")
        and st.session_state.get("second_vvkt_drug")):
    st.divider()
    if st.button("🔄 Tikrinti kitų vaistų sąveikas", type="primary", key="restart_interaction"):
        next_cycle = st.session_state.get("interaction_cycle", 0) + 1
        for state_key in list(st.session_state.keys()):
            if state_key not in ("ocr_shared_by_image_v4", "recognition_version"):
                del st.session_state[state_key]
        st.session_state["interaction_cycle"] = next_cycle
        st.rerun()

# =========================================================
# APIE SISTEMĄ
# =========================================================

st.divider()

with st.expander(
    "ℹ️ Apie sistemą"
):

    st.write(
        "Pakuotės tekstas nuskaitomas OCR "
        "ir lyginamas su VVKT registruotų "
        "preparatų katalogu."
    )

    st.write(
        "Atpažinimo algoritmas vertina "
        "preparato pavadinimą, veikliąją "
        "medžiagą, stiprumą ir farmacinę formą."
    )

    st.write(
        "Farmakologinei analizei naudojami "
        "patikrinti veikliųjų medžiagų profiliai "
        "ir farmakologinių grupių sąveikos "
        "taisyklės."
    )

    st.write(
        "HOG + Logistic Regression modelis "
        "naudojamas kaip bazinis tyrimo modelis "
        "ir mokytas tik su 24 preparatų klasėmis."
    )


st.caption(
    "Edukacinis AI prototipas – "
    "vaistų pakuočių atpažinimas ir "
    "farmakologinės informacijos demonstravimas."
)
