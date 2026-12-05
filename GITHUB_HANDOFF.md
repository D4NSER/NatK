# Privati GitHub saugykla ir perdavimas komandai

Šis aplankas dar nėra Git repozitorijus ir nėra prijungtas prie GitHub. Toliau pateiktos komandos skirtos naujai **tuščiai privačiai** GitHub saugyklai. Jos nieko automatiškai neįkelia.

## 1. Ką kelti ir ko nekelti

### Kol nepatikrintos straipsnių platinimo teisės

Nekelkite `data/raw/` ar `data/processed/` turinio. `articles.csv` ir `articles_clean.csv` turi pilnus straipsnių tekstus. Pirminio rinkinio `LICENSE` yra Apache 2.0, bet jo README nurodo, kad straipsniai surinkti iš AllSides; licencijos failas pats savaime nepatvirtina trečiųjų šalių straipsnių platinimo teisių. Privatus GitHub repo šio klausimo neišsprendžia.

`data/raw/` ir `data/processed/` jau įtraukti į `.gitignore`. Saugiausias komandos darbo variantas — GitHub dalintis skriptais ir dokumentacija, o kiekvienam nariui atskirai gauti pirminį rinkinį ir lokaliai sugeneruoti apdorotus failus.

Siūlomas pradinis failų rinkinys:

- `README.md`, `RESULTS_LT.md`, šis vadovas, `requirements.txt`
- `scripts/`, `tests/`, `.gitignore`
- `data/lexicon_candidates.csv` ir `data/publication_aliases.csv` — tik jei kurso / projekto taisyklės leidžia dalintis šiais nedideliais sąrašais

Neįtraukite straipsnių tekstų, paslapčių, `.env` failų, laikinų failų ar asmeninių duomenų. Splitų ID, žodyno įverčius ar kitus išvestinius failus dėkite tik po atskiros dalijimosi sąlygų patikros.

## 2. Sukurti privačią saugyklą GitHub

1. GitHub pasirinkite **New repository**, suteikite projektui pavadinimą ir pasirinkite **Private**.
2. Kadangi projektas jau turi `README.md`, kurdami saugyklą nepridėkite automatinio README, `.gitignore` ar licencijos failo. Taip išvengsite nesusijusių pradinių commitų ir konfliktų.
3. Prieš įkeldami failus, patikrinkite projekto / kurso duomenų dalijimosi taisykles. Jei teisė dalintis straipsnių tekstais nepatvirtinta, jų nekelkite net į privačią saugyklą.

## 3. Vietiniame Windows projekte paruošti pirmą commit

Atidarykite PowerShell ir pereikite į projekto aplanką:

```powershell
cd "C:\path\to\projektas"
git init -b main
git status --short
git check-ignore -v data\raw\ data\processed\
```

`git check-ignore` turi parodyti, kad `data/raw/` ir `data/processed/` ignoruojami. Pridėkite tik leidžiamus failus, ne `git add .`:

```powershell
git add .gitignore README.md RESULTS_LT.md GITHUB_HANDOFF.md requirements.txt scripts tests
```

Kandidatų ir leidinių aliasų sąrašus pridėkite tik tada, kai patikrinote, kad juos galima dalintis:

```powershell
git add data\lexicon_candidates.csv data\publication_aliases.csv
```

Prieš commit būtinai peržiūrėkite, kas įtraukta:

```powershell
git status --short
git diff --cached --name-only
git diff --cached --stat
git diff --cached --check
```

Sąraše neturi būti `data/raw/`, `data/processed/`, straipsnių tekstų, `.env` ar prisijungimo duomenų. Jei netyčia įtraukėte neleistiną failą, sustokite ir pašalinkite jį iš staging prieš commit; nebandykite slėpti problemos ją push'inę.

Konkretaus netyčia įtraukto failo pašalinimas iš staging, nekeičiant jo vietinės kopijos:

```powershell
git restore --staged -- data\processed\articles_clean.csv
```

Kai sąrašas patikrintas:

```powershell
git commit -m "Document preprocessing and prepare team handoff"
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

Pakeiskite `OWNER/REPOSITORY` savo GitHub paskyros / organizacijos ir saugyklos pavadinimais. Prisijunkite per Git Credential Manager arba oficialų GitHub prisijungimo langą; niekada nedėkite tokeno į URL, failą ar commitą.

## 4. Pakviesti kitus narius

Privačioje GitHub saugykloje atidarykite **Settings → Collaborators and teams** (arba **Manage access**) ir pakvieskite kitus du komandos narius pagal jų GitHub paskyras. Suteikite tik jų darbui reikalingą prieigos lygį.

## 5. Komandos nario paruošimas

Kiekvienas narys, turintis prieigą, gali klonuoti kodą ir lokaliai paruošti duomenis:

```powershell
git clone https://github.com/OWNER/REPOSITORY.git
cd REPOSITORY
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\prepare_data.py --download
python scripts\clean_data.py
```

Tai atsisiunčia originalų rinkinį į `data/raw/` ir sukuria apdorotus failus `data/processed/`; jie lieka tik lokaliame kompiuteryje dėl `.gitignore`. Prieš naudodami duomenis nariai turi laikytis pirminio rinkinio sąlygų. Jei upstream rinkinys pasikeičia, mokymo ir testavimo rezultatai gali skirtis; komandai verta užfiksuoti atsisiuntimo versiją / datą.

## 6. Tęsti klasifikavimą

Klasifikavimo darbui naudokite `data/processed/articles_clean.csv` ir `data/processed/splits_clean_media.csv` savo kompiuteryje. Mokykite tik `train`, pasirinkite parametrus pagal `valid`, o `test` palikite vienkartiniam galutiniam vertinimui. `media` validation dalis labai nesubalansuota (1 640 left ir 98 right), todėl pateikite macro-F1, kiekvienos klasės precision/recall ir confusion matrix, ne vien accuracy. Daugiau rezultatų bei apribojimų aprašyta [RESULTS_LT.md](./RESULTS_LT.md).
