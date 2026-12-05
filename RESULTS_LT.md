# Atliktų darbų rezultatai

Šiame etape užbaigti trys darbai: duomenų paruošimas, straipsnių valymas ir left/right frazių žodyno sudarymas. Tai paruošiamasis etapas — ML klasifikatorius dar neapmokytas ir jo tikslumas dar nevertintas.

## 1. Duomenys ir padalijimai

| Rodiklis | Rezultatas |
|---|---:|
| Iš viso nuskaityta | 37 554 |
| Pašalinta `center` | 10 815 |
| Palikta `left` | 13 005 |
| Palikta `right` | 13 734 |

Etiketės perkoduotos į `left = 0`, `right = 1`. Publikacijos domenas išvedamas iš `source_url`, o jei jo nėra — iš straipsnio `url`. Tai patikimesnis grupavimo požymis nei `source`, nes šiame lauke kartais įrašytas autorius, komentatorius ar kitas asmuo.

### `media` split

| Dalis | Visi | Left | Right |
|---|---:|---:|---:|
| Train | 19 102 | 8 861 | 10 241 |
| Validation | 1 738 | 1 640 | 98 |
| Test | 1 001 | 402 | 599 |
| Nepriskirta | 4 898 | 2 102 | 2 796 |

Train, validation ir test leidinių domenai nesikerta. Tai leidžia vertinti, ar modelis veikia su leidiniais, kurių nematė mokymo metu. Tačiau validation dalis labai nesubalansuota (1 640 left ir tik 98 right), todėl vienas bendras rodiklis gali slėpti prastą mažumos klasės rezultatą. Klasifikavimo etape verta pateikti bent kiekvienos klasės precision/recall, macro-F1 ir confusion matrix.

### `random` split

| Dalis | Visi | Left | Right |
|---|---:|---:|---:|
| Train | 19 990 | 9 750 | 10 240 |
| Validation | 4 998 | 2 438 | 2 560 |
| Test | 1 001 | 402 | 599 |
| Nepriskirta | 750 | 415 | 335 |

`random` padalijime leidinių domenai persidengia tarp dalių. Jis tinka įprastam atsitiktinio padalijimo palyginimui, bet gali duoti optimistišką įvertį, jei modelis išmoksta leidiniams būdingų požymių. Leidinių atsparumą geriau vertinti `media` splitu. Abiejuose oficialiuose splituose dalis straipsnių nepriskirta — jų negalima tyliai laikyti train ar test duomenimis.

## 2. Valymas

| Etapas | Straipsnių skaičius |
|---|---:|
| Prieš valymą | 26 739 |
| Po valymo | 26 728 |
| Pašalinta dublikatų pagal tekstą | 4 |
| Pašalinta dublikatų pagal URL | 7 |

Po valymo liko 12 999 left ir 13 729 right straipsniai. Aptikti 36 pasikartojantys paragrafai, pasirodę bent 20 straipsnių; iš 4 221 straipsnio pašalinta 4 502 tokių pasikartojimų kopijos. „4 502“ yra pašalintų fragmentų skaičius, o ne pašalintų straipsnių skaičius. Tuščių tekstų neliko.

Taip pat šalinamos nuorodos, el. paštai, `@vardai`, `pic.twitter`, nuotraukų parašai, reklamos ir analizės / nuomonės žymos bei dažni leidinių įterpti naujienlaiškių ir vaizdo valdikliai. Leidinių aliasai pašalinami globaliai; `source` asmenvardžiai ir `authors` vardai šalinami tik konkretaus straipsnio tekste. Taip išvengiama, kad, pavyzdžiui, šaltinio lauke esantis politiko vardas būtų ištrintas iš visų straipsnių.

## 3. Frazės ir galutinis žodynas

Kandidatų rinkinyje yra 172 left ir 187 right frazės. Tekstams ir frazėms vienodai taikomas NLTK anglų Snowball stemmeris — tai **kamieninimas**, ne lematizavimas. Skaičiavimui naudota tik `media` train dalis.

Frazės dažnis yra train straipsnių, kuriuose ji pasirodo, skaičius. Dažniai normalizuojami pagal tos klasės straipsnių skaičių, su nedideliu pseudodažniu, kad nulinis skaičius nedalintų iš nulio:

```text
left_rate  = (left_articles + 0.5) / (left_train_documents + 1)
right_rate = (right_articles + 0.5) / (right_train_documents + 1)
rate_ratio = max(left_rate, right_rate) / min(left_rate, right_rate)
```

Kandidatas atrenkamas, jei pasitaiko bent 10 train straipsnių, jo santykis yra bent 1.5 ir dažnis didesnis tai pusei, kuriai frazė priskirta. Galutiniame faile atrinkta po 50 frazių kiekvienai pusei; mažiausias atrinktų frazių dažnis — 10, mažiausias santykis — 1.557.

**Kaip tai aiškinti:** santykis 1.557 reiškia, kad frazės normalizuotas dažnis vienoje pusėje yra bent 1.557 karto didesnis už kitos pusės dažnį pagal naudotą formulę. Tai nėra 55.7 % tikimybė, modelio tikslumas ar įrodymas, kad straipsnis priklauso tai pusei. Žodynas yra atrinktų požymių rinkinys; jo klasifikavimo kokybė dar turi būti patikrinta atskirai, nenaudojant test duomenų atrankai.

## Ką daryti klasifikavimo etape

1. Naudoti išvalytų straipsnių CSV ir su jais suderintą `splits_clean_media.csv`.
2. Mokyti modelius tik `train` dalyje, rinktis parametrus pagal `validation`, o `test` naudoti tik galutiniam vertinimui.
3. Palyginti su paprastu baseline ir pateikti accuracy, macro-F1, kiekvienos klasės precision/recall bei confusion matrix.
4. Atskirai aptarti publisher-disjoint split rezultatą ir nesubalansuotą validation dalį. Nepateikti žodyno dažnių santykio kaip klasifikatoriaus kokybės rodiklio.

## Duomenų ir dalijimosi pastaba

Pirminio `Article-Bias-Prediction` repozitorijaus aplanke yra Apache 2.0 licencija, o jo README nurodo, kad straipsnių tekstai surinkti iš AllSides. Vien šis LICENSE failas nepatvirtina trečiųjų šalių straipsnių tekstų platinimo teisių. Todėl žalių ar išvalytų straipsnių teksto CSV nereikėtų kelti į GitHub, kol dalijimosi teisė nepatvirtinta — ir privati saugykla šio klausimo savaime neišsprendžia. Saugus atkūrimo būdas: komandos nariai klonuoja kodą, patys gauna pirminį rinkinį pagal jo sąlygas ir paleidžia paruošimo skriptus.
