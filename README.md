# JAV straipsnių politinės pusės atpažinimas

## Tikslas

Pagal straipsnio tekstą nustatyti, ar jis pažymėtas kaip kairės (`left`), ar dešinės (`right`) krypties. Išvalius duomenis ir atmetus `center` klasę, liko 26 728 straipsniai. Duomenų šaltinis – [„Article Bias Prediction“](https://github.com/ramybaly/Article-Bias-Prediction).

## Uždaviniai ir indėlis

1. Marija - Išvalyti straipsnių tekstus, pašalinti dublikatus ir kiekvienam padalijimui atrinkti po 50 frazių kiekvienai pusei.
2. Mantas - Palyginti klasifikavimą pagal žodyną su keturiais mašininio mokymosi modeliais, naudojant TF-IDF žodžių ir jų porų svorius.
3. Dominykas - Peržiūrėti svarbiausius logistinės regresijos žodžius bei klaidas. Palyginti dvi politines ašis, sudarytas iš žodyno frazių ir iš svarbiausių modelio žodžių.

## Rezultatai

Abiejuose bandymuose naudoti tie patys 1 001 testavimo straipsniai. Padalijime pagal leidinį mokymo ir testavimo leidiniai nesutapo. Lentelėje pateiktas abiejų klasių F1 vidurkis (macro-F1). Politinių ašių slenksčiai parinkti mokymo aibėje.

| Metodas | Atsitiktinis | Pagal leidinį |
| --- | ---: | ---: |
| Žodyno klasifikatorius | 0,518 | 0,525 |
| Logistinė regresija | 0,758 | 0,702 |
| Multinominis naivusis Bajeso klasifikatorius | 0,705 | 0,649 |
| Linear SVC | 0,774 | 0,702 |
| K artimiausių kaimynų metodas | 0,426 | 0,450 |
| Politinė ašis iš žodyno frazių | 0,52 | 0,51 |
| Politinė ašis iš logistinės regresijos žodžių | 0,47 | 0,45 |

Maždaug trijuose iš keturių testavimo straipsnių žodyno frazių neradome. Geriausią rezultatą atsitiktiniame padalijime pasiekė „Linear SVC“. Su nematytais leidiniais jo ir logistinės regresijos rezultatai buvo beveik vienodi.

## Paleidimas

Komandas vykdykite projekto kataloge „Python 3.11“ virtualioje aplinkoje.

```sh
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md
python scripts/prepare_data.py --download
python scripts/clean_data.py
python scripts/build_dictionary.py --max-final 50
python scripts/build_dictionary.py --splits data/processed/splits_clean_random.csv --max-final 50 --output-dir data/processed/lexicon_random
python -m scripts.evaluate_classifiers lexicon
python -m scripts.lemmatize_articles
python -m scripts.evaluate_classifiers ml
python scripts/top_words.py
python scripts/political_axis.py
```

Straipsniai saugomi lokaliai aplankuose `data/raw/` ir `data/processed/`, ataskaitos – `reports/`, o išsaugoti modeliai – `models/`.
