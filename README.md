# JAV politinių straipsnių krypties žodynas

Python pipeline duomenų paruošimui, valymui ir left/right kandidatinių frazių įvertinimui. Naudojamas `ramybaly/Article-Bias-Prediction` rinkinys. 

- [Atliktų darbų rezultatų paaiškinimas](./RESULTS_LT.md)
- [Perdavimas komandai](./GITHUB_HANDOFF.md)

## Komandos užduočių paskirstymas

> **Agentams:** prieš pradėdami darbą nustatykite, kurio nario užduotį vykdote, ir laikykitės žemiau pateikto paskirstymo. Detalios 4–7 punktų instrukcijos (failai, splitai, išvesčių vietos) yra skyriuje [Tolimesnės užduotys](#tolimesnės-užduotys-klasifikavimas-ir-politinė-ašis-47). Nekelkite straipsnių tekstų (`data/raw/`, `data/processed/`) į GitHub.

| Narys | Punktai | Būsena |
|---|---|---|
| 1 narys – Marija | 1. Duomenys, 2. Valymas, 3. Žodynas | Atlikta (`scripts/prepare_data.py`, `scripts/clean_data.py`, `scripts/build_dictionary.py`) |
| 2 narys – Mantas | 4. Klasifikavimas pagal žodyną, 5. ML klasifikatoriai | Vykdoma |
| 3 narys – Dominykas | 6. Svarbiausi žodžiai, 7. Politinė ašis | Vykdoma (6 punktui reikia 2 nario logistinės regresijos modelio) |

Priklausomybės: 4 ir 5 punktai naudoja 1 nario išvalytus duomenis, splitus ir žodyną; 6 punktas naudoja 5 punkto išsaugotą logistinės regresijos modelį ir vektorizatorių; 7 punktas naudoja 1 nario žodyną ir 6 punkto žodžius.

### 1 narys: 1, 2 ir 3 punktai

**1. Duomenys**

- Atsisiųsti `ramybaly/Article-Bias-Prediction`, nuskaityti JSON failus į pandas lentelę.
- Pašalinti center straipsnius (`bias_text == "center"`). Lieka left 13 005 ir right 13 734 straipsnių.
- Naudoti `content_original`, `bias`, `source`, `authors`, `topic`, `url`.
- Nuskaityti padalijimus `splits/random` ir `splits/media` ir iš jų taip pat išmesti center ID.
- Patikrinti, ar media padalijime testavimo leidiniai nesutampa su mokymo leidiniais. Jei sutampa, susidaryti savo padalijimą su `GroupShuffleSplit`.
- Etiketes pakeisti į dvejetaines: left = 0, right = 1.

**2. Valymas**

- Pašalinti eilutes, kurios kartojasi 20+ straipsnių (copyright, newsletter ir kiti šablonai).
- Reguliariosiomis išraiškomis pašalinti nuorodas, el. paštus, @vardus, pic.twitter, nuotraukų parašus, „ADVERTISEMENT“, „ANALYSIS/OPINION:“.
- Pašalinti leidinių pavadinimus (iš `source` ir rankomis papildytą sąrašą) ir autorių vardus (iš `authors`).
- Pašalinti dublikatus pagal tekstą ir URL, sutvarkyti tarpus.
- Patikrinti: lentelė „prieš / po“ ir kelių straipsnių peržiūra.
- Išsaugoti išvalytą CSV ir padalijimus visai komandai.

**3. Žodynas**

- Surašyti 150–300 left / right kandidatų frazių pagal temas. CSV: frazė, pusė, tema.
- Mokymo aibėje suskaičiuoti kiekvienos frazės dažnį left ir right straipsniuose ir apskaičiuoti santykį.
- Išmesti retas (< 10) ir neatskiriančias (santykis arti 1) frazes.
- Subalansuoti po 50–100 frazių kiekvienai pusei, suderinti su lemavimu.
- Išsaugoti galutinį žodyną.

### 2 narys: 4 ir 5 punktai

**4. Klasifikavimas pagal žodyną**

- Suskaičiuoti left ir right frazes kiekviename straipsnyje.
- Balas = (right − left) / (right + left).
- Balas > 0 reiškia right, balas < 0 reiškia left.
- Jei balas = 0 (lygiai arba nerasta frazių), priskirti dažnesnę mokymo aibės klasę ir šiuos atvejus suskaičiuoti atskirai.
- Įvertinti testavimo aibėje (abu padalijimai): `classification_report`, klaidų matrica.
- Pateikti du rezultatus: visiems straipsniams ir tik tiems, kuriuose rasta bent viena frazė.
- Apskaičiuoti, kiek procentų straipsnių neturi nė vienos žodyno frazės.

**5. ML klasifikatoriai**

- Paruošti konvejerį su duomenų imtimi, kol 1 narys valo duomenis.
- Mažosios raidės, lemavimas (išsaugoti rezultatą).
- `TfidfVectorizer(ngram_range=(1,2), min_df=5)`.
- `LogisticRegression`, `MultinomialNB`, `LinearSVC`, `KNeighborsClassifier` per `Pipeline`.
- `GridSearchCV` mokymo aibėje.
- Testuoti abiem padalijimais: atsitiktiniu ir pagal leidinį (nematyti leidiniai).
- `classification_report`, klaidų matricos, suvestinė lentelė.
- Išsaugoti geriausią logistinės regresijos modelį ir vektorizatorių 3 nariui.

### 3 narys: 6 ir 7 punktai

**6. Svarbiausi žodžiai**

- Iš 2 nario logistinės regresijos paimti `coef_[0]` ir `get_feature_names_out()`.
- 30 didžiausių teigiamų koeficientų yra right žodžiai, 30 mažiausių neigiamų yra left žodžiai.
- Jei tarp jų yra leidinių pavadinimų ar šablonų žodžių, pranešti 1 nariui.
- Palyginti su 1 nario žodynu: kurie sutampa, kurių nėra žodyne.
- Peržiūrėti apie 20 neteisingai klasifikuotų straipsnių ir aprašyti klaidų tipus.

**7. Politinė ašis**

- spaCy `en_core_web_md`.
- Left frazių vektorių vidurkis duoda kairės tašką, right frazių vidurkis dešinės tašką.
- Ašis = dešinės taškas − kairės taškas.
- Kiekvienam straipsniui: `doc.vector` (be nereikšmingų žodžių), tada kosinusinis panašumas su ašimi.
- Histograma dviem klasėms.
- Slenkstį parinkti mokymo aibėje (pradžiai 0), įvertinti testavimo aibėje.
- Sudaryti dvi ašis: iš 1 nario žodyno ir iš 6 punkto žodžių. Palyginti jas.

### Papildomai (nepaskirstyta)

- **Pridėti center:** pakartoti 4, 5 ir 7 punktus su trimis klasėmis ir palyginti su dvejetainiu variantu.
- **Tikslumas pagal temą:** F1 kiekvienai `topic` reikšmei.
- **Tik antraštės:** ML vien su `title` ir palyginimas su pilnu tekstu.
- **Žodyno išplėtimas:** `most_similar` kiekvienai frazei, papildytas žodynas, 4 punktas iš naujo.
- **NER:** dažniausi PERSON ir ORG kiekvienai klasei.
- **LDA:** 10–15 temų ir jų dalis left ir right straipsniuose.
- **Savas Word2Vec:** atskiri modeliai left ir right tekstams, `most_similar` palyginimas.
- **Transformeris:** DistilBERT arba RoBERTa Colab aplinkoje, palyginimas su 5 punktu.
- **Išorinis testas:** SemEval-2019 Task 4 imtis.

## Paleidimas

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\prepare_data.py --download
python scripts\clean_data.py
```

Jei duomenų rinkinys jau atsisiųstas, jį galima nurodyti be `--download`:

```powershell
python scripts\prepare_data.py --dataset-dir data\raw\Article-Bias-Prediction
```

`prepare_data.py` parsisiunčia originalaus GitHub repo ZIP archyvą (kai nurodyta `--download`), skaito `data/jsons/*.json` ir TSV padalijimus `data/splits/{random,media}`. Paliekami tik `left=0` ir `right=1`; `center` pašalinama. Publikacijos domenas išvedamas iš `source_url` (arba `url`, jei pirmojo nėra). Jei `media` split-ių domenai persidengia, sukuriamas domenais grupuotas train/valid/test padalijimas. Dabartiniame rinkinyje `media` padalijimų domenai jau nesikerta, todėl oficialūs ID palikti.

Pagrindiniai rezultatai išsaugomi `data/processed/`. `articles.csv` yra center pašalintas pradinis duomenų rinkinys; `articles_clean.csv` – išvalytas. Split failuose saugomi ID ir split pavadinimai. `dataset_summary.csv`, `cleaning_summary.csv`, `repeated_templates.csv` ir `cleaning_examples.csv` skirti patikrai. Neapdoroti ir sugeneruoti duomenys ignoruojami Git; straipsnių tekstų nekelkite į GitHub, kol nepatvirtinta teisė juos platinti. Pirminio rinkinio Apache 2.0 licencija savaime nepatvirtina AllSides straipsnių tekstų platinimo teisių. Komandos nariai gali lokaliai atsisiųsti rinkinį ir atkurti išvestis šiame README aprašytomis komandomis.

## Publikacijų pavadinimai

Valymas globaliai pašalina tik rankiniu būdu patikrintus leidinių aliasus iš `data/publication_aliases.csv`. Konkretaus straipsnio `source` ir `authors` vardai šalinami tik iš to straipsnio teksto, kad, pavyzdžiui, šaltinio lauke esantis politiko ar komentatoriaus vardas nebūtų ištrintas iš visų kitų straipsnių. Aliasų sąrašą galima papildyti rankiniu būdu rastais leidinių pavadinimais bei rašybos variantais (`name` stulpelis). Prieš dalijantis galutiniu rinkiniu patikrinkite `cleaning_examples.csv`, kad pašalinimai nebūtų pernelyg agresyvūs.

## Kandidatų žodynas

Užpildykite `data/lexicon_candidates.csv` 150–300 frazių kiekvienai pusei. Privalomi stulpeliai: `phrase,side,topic`, kur `side` yra `left` arba `right`. Kiekviena frazė skaičiuojama kaip straipsnių, kuriuose ji pasirodo, dažnis. Straipsnių tekstams ir frazėms vienodai taikomas anglų Snowball stemmeris (tai kamieninimas, ne lematizavimas). Skaičiavimas vyksta tik pasirinkto split mokymo dalyje.

```powershell
python scripts\build_dictionary.py --splits data\processed\splits_clean_media.csv --max-final 50
```

Frazė turi pasitaikyti bent 10 mokymo straipsnių, jos santykis tarp normalizuotų left/right dažnių turi siekti bent `1.5`, o priskirtos pusės dažnis turi būti didesnis. Parametrai keičiami CLI parinktimis; visų kandidatų dažniai ir filtravimo rezultatai išsaugomi `dictionary_candidate_scores.csv`. Galutiniam subalansuotam 50+50 žodynui naudokite `--max-final 50`; jei atrinktų frazių kuri nors pusei mažiau nei 50, pipeline sustoja su klaida.

## Tolimesnės užduotys: klasifikavimas ir politinė ašis (4–7)

Šiame skyriuje aprašytos kitos komandos užduotys; jų klasifikavimo skriptai, modeliai ir ataskaitos dar turi būti paruošti. `data/raw/` šioms užduotims nereikia, jei komanda jau turi apdorotus failus.

### Naudojami įvesties failai

| Failas | Paskirtis |
|---|---|
| `data/processed/articles_clean.csv` | Pagrindinis švarus tekstas `content_clean`, dvejetainė etiketė `bias` (`0` = left, `1` = right) ir straipsnio `ID`. Naudokite šį, o ne nevalytą `articles.csv`. |
| `data/processed/splits_clean_random.csv` | Atsitiktinio padalijimo `ID`, `split` ir `bias`; naudokite atskirai kaip random eksperimento train/valid/test padalijimą. |
| `data/processed/splits_clean_media.csv` | Leidiniais grįsto padalijimo `ID`, `split` ir `bias`; naudokite atskirai kaip unseen-publisher eksperimento padalijimą. |
| `data/processed/political_dictionary.csv` | Galutinis frazių žodynas su `phrase` ir `side`, atrinktas naudojant `media` train duomenis; naudokite `media` eksperimentui. |
| `data/lexicon_candidates.csv` | Pradinės frazės; reikia tik tada, jei iš naujo skaičiuojamas galutinis žodynas. |

Split failus su straipsniais sulygiuokite pagal `ID`. Kiekvienam splitui atskirai naudokite tik `train` mokymui, `valid` pasirinkimams, o `test` – galutiniam vertinimui. `media` splitas skirtas įvertinti perkėlimą į nematytus leidinius; `random` splitas yra palyginimui ir gali turėti tuos pačius leidinius skirtingose dalyse. Į eksperimentą įtraukite tik split faile esančius straipsnius.

### 4. Klasifikavimas pagal žodyną

1. Naudokite `content_clean` ir kiekvieno eksperimento train duomenimis sudarytą žodyną. Esamas `data/processed/political_dictionary.csv` tinka `media` splitui. Kad `random` testo informacija nepatektų žodyno atrankoje į mokymą, jį sudarykite atskirai:

   ```powershell
   python scripts\build_dictionary.py --splits data\processed\splits_clean_random.csv --max-final 50 --output-dir data\processed\lexicon_random
   ```

   Taip gausite `data/processed/lexicon_random/political_dictionary.csv`; šiam žingsniui naudojami ir `data/lexicon_candidates.csv`, ir `articles_clean.csv`. Frazes bei tekstą apdorokite tuo pačiu Snowball kamieninimu, kuris naudojamas žodyno sudarymo skripte.
2. Kiekviename straipsnyje suskaičiuokite aptiktas left ir right frazių atitiktis: `left_count` ir `right_count`. Apskaičiuokite `score = (right_count - left_count) / (right_count + left_count)`.
3. Jei `score > 0`, priskirkite right; jei `score < 0`, priskirkite left. Jei `score = 0`, priskirkite to split `train` dalies dažnesnę klasę. Atskirai suskaičiuokite lygių left/right atitikčių ir atvejų be nė vienos frazės skaičius.
4. Abu splitus vertinkite tik jų `test` dalyse. Kiekvienam splitui pateikite `classification_report` ir confusion matrix:
   - visiems testavimo straipsniams, įskaitant priskirtus pagal dažnesnę train klasę;
   - tik testavimo straipsniams, kuriuose rasta bent viena žodyno frazė.
5. Apskaičiuokite ir pateikite procentą testavimo straipsnių, kuriuose nerasta nė vienos frazės. Ataskaitas siūloma saugoti `reports/lexicon_*.txt` ir `reports/lexicon_*.csv`.

### 5. ML klasifikatoriai

1. Iš `articles_clean.csv` naudokite `content_clean`, `ID` ir `bias`. Mažosiomis raidėmis paverskite ir lemuokite tekstą, nekeisdami `articles_clean.csv`; išsaugokite atskirą rezultatą, pvz. `data/processed/articles_lemmatized.csv`, su `ID`, `bias` ir `content_lemma` stulpeliais.
2. Kiekvieną split failą naudokite atskiram eksperimentui. Taikykite `TfidfVectorizer(ngram_range=(1, 2), min_df=5)` ir šiuos klasifikatorius `Pipeline` viduje: `LogisticRegression`, `MultinomialNB`, `LinearSVC`, `KNeighborsClassifier`.
3. `GridSearchCV` vykdykite tik `train` duomenims (vidinė kryžminė validacija). Modelių ir parametrų pasirinkimui naudokite `valid`; `test` nelieskite iki galutinio vertinimo. Tai pakartokite random ir media splitams.
4. Kiekvienam modeliui pateikite `classification_report` ir confusion matrix; suvestinėje palyginkite splitą, modelį, geriausius parametrus ir pagrindines metrikas (įskaitant macro-F1).
5. 3 nariui išsaugokite geriausią logistinės regresijos pilną `Pipeline` ir jo TF-IDF vektorizatorių atskirai kiekvienam splitui, pvz. `models/logistic_regression_media.joblib`, `models/tfidf_vectorizer_media.joblib` ir atitinkamus failus su `_random` priesaga. Rezultatų suvestines siūloma saugoti `reports/`.

### 6. Svarbiausi žodžiai ir klaidų analizė

1. Paimkite 5 užduoties geriausią logistinės regresijos modelį ir jo vektorizatorių. Iš klasifikatoriaus gaukite `coef_[0]`, o iš vektorizatoriaus – `get_feature_names_out()`.
2. Surikiuokite koeficientus: 30 didžiausių teigiamų požymių laikykite right, 30 mažiausių neigiamų – left. Kadangi `bias=1` yra right, teigiamas logistinės regresijos koeficientas atitinka right kryptį.
3. Išsaugokite sąrašą, pvz. `reports/top_words.csv` (`split`, `rank`, `word`, `side`, `coefficient`). Palyginkite jį su atitinkamam splitui naudotu žodynu: nurodykite sutampančias ir tik viename sąraše esančias frazes. Jei randate leidinių pavadinimų ar šablonų požymių, perduokite juos 1 nariui patikrinti.
4. Galutiniame testavimo rinkinyje atrinkite apie 20 neteisingai klasifikuotų straipsnių, peržiūrėkite jų tekstus ir užrašykite klaidų tipus. Klaidų peržiūra skirta analizei, ne parametrų derinimui pagal testą; pavyzdžius/analizę saugokite `reports/`.

### 7. Politinė ašis

1. Atskirai įdiekite spaCy vidutinį anglų modelį: `python -m pip install spacy`, tada `python -m spacy download en_core_web_md`. Jis nurodytas šiai užduočiai, bet dar nėra `requirements.txt`.
2. Kiekvienam splitui pirmą ašį sudarykite iš to splitui naudoto žodyno left/right `phrase` eilučių; antrą – iš 6 užduoties to paties split modelio left/right žodžių `reports/top_words.csv`. Kiekvieną frazę paverskite vektoriumi, apskaičiuokite atitinkamos pusės frazių vektorių vidurkį ir ašį `right_mean - left_mean`.
3. Straipsniams naudokite `content_clean`. Iš teksto ir frazių vektorių skaičiavimo išmeskite spaCy stop žodžius, skyrybą ir tarpus; tuščią vektorių turinčius tekstus pažymėkite atskirai. Apskaičiuokite kiekvieno straipsnio vektoriaus kosinusinį panašumą su ašimi.
4. Slenkstį pasirinkite tik `train` dalyje (pradinis slenkstis – `0`), tada įvertinkite `valid` ir galutinai `test` dalyje, atskirai random ir media splitams. Pateikite histogramas left/right klasėms ir klasifikavimo metrikas.
5. Palyginkite abi ašis: žodyno ir logistinės regresijos top žodžių. Rezultatus bei histogramas siūloma saugoti `reports/axis_*.csv` ir `reports/axis_*.png`.

## Šio paleidimo rezultatai ir būsena

- Iš 37 554 straipsnių pašalinta 10 815 `center` įrašų; liko 13 005 left ir 13 734 right straipsniai.
- `media` split domenai, išvesti iš `source_url`/`url`, nesikerta: 19 102 train, 1 738 validation ir 1 001 test straipsnis; 4 898 dvejetainiai straipsniai oficialiam media split nepriskirti. `random` split nepriskiria 750 straipsnių (415 left, 335 right); random dalių domenai persidengia, kaip ir tikėtina šiam splitui.
- Valymo metu aptikti 36 pasikartojantys paragrafai, pašalintos 4 502 jų kopijos iš 4 221 straipsnių. Pašalinti 4 dublikatai pagal tekstą ir 7 pagal URL; liko 26 728 straipsniai (12 999 left, 13 729 right). Šaltinio ir autoriaus vardai šalinami tik atitinkamo straipsnio tekste; globaliai šalinami tik rankiniu būdu surašyti leidinių aliasai. Išvalyti įterpti naujienlaiškių, antraščių, vaizdo ir programėlės CTA elementai.
- Kandidatų CSV turi 172 left ir 187 right frazes, be dublikatų po Snowball kamieninimo. Tik `media` train dalyje skaičiuojant, taikant dažnį ≥10 ir santykį ≥1.5, sudarytas galutinis žodynas po 50 frazių kiekvienai pusei. Mažiausias atrinktų frazių dažnis – 10 dokumentų, mažiausias santykis – 1.56. NLTK Snowball stemmeris naudojamas kamieninimui (ne lematizavimui).
- Patikra: `python -m unittest discover -s tests -v` — 13 testų praėjo. ML klasifikatoriai ir vektorinė politinė ašis šiame etape neįgyvendinami.

## Pastabos

- Originalaus rinkinio `bias` kodai nenaudojami kaip dvejetainės etiketės; jos nustatomos pagal `bias_text`.
- Dublikatai identifikuojami pagal išvalytą tekstą ir normalizuotą URL (pašalinami query parametrai ir fragmentai).
- Valymo taisyklės išsaugotos skripte; visada peržiūrėkite sugeneruotus pavyzdžius, šablonų ataskaitą ir skaičių suvestines.
