"""Atskira vaistų pakuočių vaizdų panašumo demonstracija. Ne klinikinė sistema."""
import streamlit as st
from pakuociu_atpazinimas import compare_image, CATALOG

st.set_page_config(page_title='Nemokama pakuočių patikra', page_icon='💊')
st.title('💊 Nemokama pakuočių vaizdų patikra')
st.info('Bandomasis vietinis vaizdų palyginimas. OCR ir interneto paslaugos nenaudojamos. Nereikia API rakto ar mokėjimo kortelės.')
st.caption('Šiuo metu kataloge: ' + ', '.join(x['name'] for x in CATALOG) + '. Tai tik dvi pavyzdinės pakuotės.')
upload=st.file_uploader('Įkelkite pakuotės JPG arba PNG nuotrauką', type=['jpg','jpeg','png'])
if upload is not None:
    data=upload.getvalue()
    st.image(data, caption='Įkelta nuotrauka', width=400)
    if len(data)>12*1024*1024:
        st.error('Didelis failas. Šiame prototipe leidžiamos iki 12 MB nuotraukos.')
    else:
        with st.spinner('Tikrinamas pakuotės vaizdo panašumas…'):
            try:
                matches=compare_image(data)
            except Exception as exc:
                st.error(f'Nuotraukos nepavyko apdoroti: {type(exc).__name__}')
                matches=[]
        if matches:
            st.subheader('Galimi vizualūs atitikmenys')
            for i, match in enumerate(matches[:3],1):
                st.markdown(f'**{i}. {match["name"]}** — {match["strength"]}, {match["form"]}')
                st.warning('Vizualus panašumas **nepatvirtina** preparato tapatybės. Palyginkite visą pavadinimą, stiprumą ir farmacinę formą su pakuote bei VVKT įrašu.')
                with st.expander('Techninis sutapimo paaiškinimas'):
                    st.write('Geometriškai sutampančių vaizdo taškų:',match['inliers'])
                    st.write('Suderintų taškų dalis:',match['consistent_fraction'])
                    st.caption('Tai nėra atpažinimo tikimybė ar medicininis patikimumo balas.')
            st.caption('Vaistų sąveikų analizė šiame bandymo lange nevykdoma.')
        else:
            st.warning('Patikimo vizualaus atitikmens šiame mažame kataloge nerasta. Tai nereiškia, kad vaistas neegzistuoja. Toliau naudokite pagrindinės programos OCR ir rankinę VVKT paiešką.')
