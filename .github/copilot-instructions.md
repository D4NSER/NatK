# Instrukcijos AI agentams

Projekto užduotys, narių paskirstymas ir detalios instrukcijos yra [README.md](./README.md) skyriuje **„Komandos užduočių paskirstymas“** ir **„Tolimesnės užduotys“**. Perskaitykite juos prieš pradėdami darbą.

- Išsiaiškinkite, kurio nario punktą (1–7) vykdote, ir neperrašinėkite kitų narių darbo be prašymo.
- Naudokite `data/processed/articles_clean.csv` ir `splits_clean_{random,media}.csv`; `test` dalį naudokite tik galutiniam vertinimui.
- Niekada necommitinkite `data/raw/`, `data/processed/` ar kitų straipsnių tekstų (autorinės teisės); jie yra `.gitignore`.
- Rezultatus saugokite `reports/`, modelius – `models/`. Atnaujinkite README būsenos lentelę, kai punktas baigtas.
- Testai: `python -m unittest discover -s tests -v`.
