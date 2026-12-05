# JAV politinių straipsnių krypties žodynas

Python pipeline duomenų paruošimui, valymui ir left/right kandidatinių frazių įvertinimui. Naudojamas `ramybaly/Article-Bias-Prediction` rinkinys. Šiame etape ML klasifikatoriai ir vektorinė politinė ašis neįgyvendinami.

- [Atliktų darbų rezultatų paaiškinimas](./RESULTS_LT.md)
- [Privati GitHub saugykla ir perdavimas komandai](./GITHUB_HANDOFF.md)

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
