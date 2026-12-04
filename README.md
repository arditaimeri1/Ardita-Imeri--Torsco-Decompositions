# Torso Decompositions (SpOC 3)

Projekt për lëndën DAA, i bazuar në sfidën **Torso Decompositions** të ESA-s (SpOC 3, GECCO 2024).

## Problemi

Na jepet një graf i padrejtuar me `n` kulme. Zgjidhja është një vektor me `n + 1` numra: një permutacion i kulmeve `0 … n−1` dhe në fund një prag `t`.

Kulmet eliminohen me radhë sipas permutacionit. Kur eliminohet një kulm, të gjithë fqinjët e tij që kanë mbetur lidhen mes vete. `n − t` kulmet e fundit formojnë **torson**. Gjerësia e torsos është numri më i madh i fqinjëve që ka ndonjë kulm i torsos në momentin kur eliminohet.

Kemi dy objektiva:
- **torso sa më e madhe**, pra `t` sa më i vogël;
- **gjerësi sa më e vogël**.

Mund të dorëzohen deri në 20 vektorë për çdo graf. Cilësia e tyre matet me **hipervolumin** e frontit Pareto, me pikë referuese `(n, n)`. Nëse gjerësia në ndonjë hap të permutacionit kalon 500, zgjidhja llogaritet sikur të kishte gjerësi 501.

## Rezultatet

Të gjitha rezultatet janë kontrolluar me vlerësuesin zyrtar esa_evaluator.py. Për grafin easy arrita -1,828,612, afër top score-it -1,829,919. Për medium arrita -1,624,683, ndërsa për hard -5,421,930, ku top score është -5,493,062. Te hard rezultati u përmirësua shumë (nga -4.99M) kur zbulova që grafi përbëhet nga tri klika të mëdha, dhe te easy dhe medium zgjidhjet e neuroevolution-it u përmirësuan me kërkim lokal dhe min-degree.
## Qasja për secilin graf

### Hard: struktura e klikave

Analiza me k-core tregoi se grafi përmban **tri klika të ndara**, me 500, 400 dhe 300 kulme, dhe një pjesë të rrallë me 1226 kulme. Në secilën klikë ka kulme "të pastra", që nuk kanë asnjë fqinj jashtë saj: 375 në klikën e parë, 102 në të dytën dhe 62 në të tretën.

Vlerësuesi e llogarit secilin vektor më vete, prandaj për çdo pikë të frontit mund të përdoret një permutacion tjetër. Për çdo gjerësi të synuar `w`:

1. nga secila klikë hiqen në prefiks kulmet me shkallën aktuale më të vogël, derisa të mbeten `w + 1` kulme. Kulmet e pastra dalin të parat, sepse nuk krijojnë skaje të reja;
2. pjesa tjetër eliminohet me **min-degree**;
3. nga të gjitha pikat e fituara, me **programim dinamik** zgjidhen 20 që japin hipervolumin më të madh.

Ky algoritëm nuk ka element të rastësishëm dhe e jep të njëjtin rezultat çdo herë. Neuroevolution-i që provova më herët arriti vetëm rreth -4.99M.

### Easy: neuroevolution + kërkim lokal

1. **Neuroevolution** (`neuroevolution_easy.py`) gjen 16 zgjidhje fillestare. Renditja që ai gjen për torson është shumë e mirë: min-fill në të njëjtën torso jep gjerësi 3–5 më të madhe.
2. **Kërkimi lokal** (`improve_easy.py`, `torso_easy.py`) mban gjerësinë `f` të njëjtë dhe përpiqet ta zvogëlojë `t`. Kulmet nxirren një nga një nga prefiksi dhe futen në torso, në pozicionin ku gjerësia mbetet `≤ f`. Lëvizja pranohet vetëm nëse gjerësia nuk rritet.

Kështu `t` u zvogëlua me 200–300 hapa për pothuajse çdo pikë. Për shembull, për `f = 14` nga 368 në 119.

### Medium: neuroevolution + min-degree

Edhe këtu ka një pjesë të dendur prej 275 kulmesh, por gjerësia e madhe, rreth 270, vjen nga pjesa tjetër e grafit.

1. Nga çdo permutacion i neuroevolution-it (`results/pareto_medium.txt`) nxirren **të gjitha** pikat `(f, t)`, jo vetëm ato që u ruajtën. Pika `f = 262` te `t = 0` vjen nga neuroevolution-i.
2. Shtohen pika nga 200 renditje me min-degree me barazime të zgjidhura rastësisht.
3. Me programim dinamik zgjidhen 20 pikat më të mira.

## Skedarët

| Skedari | Përshkrimi |
|---|---|
| `esa_evaluator.py` | Vlerësuesi zyrtar i sfidës |
| `torso.py` | Leximi i grafit dhe funksione ndihmëse për neuroevolution |
| `data/spoc3/torso/` | Grafet `easy.gr`, `medium.gr`, `hard.gr` |
| **Easy** | |
| `neuroevolution_easy.py` | Neuroevolution, shkruan `pareto_easy.txt` |
| `submission_easy.json` | Zgjidhjet fillestare të neuroevolution-it |
| `torso_easy.py` | Funksionet e kërkimit lokal |
| `improve_easy.py` | Ekzekuton kërkimin lokal, shkruan `pareto_easy_improved.txt` |
| `submission_easy_improved.py` | Vlerësim zyrtar dhe krijim i `submission_easy_improved.json` |
| **Medium** | |
| `neuroevolution_medium.py` | Neuroevolution, shkruan `results/pareto_medium.txt` |
| `medium_points.py` | Nxjerr pikat dhe shton min-degree, shkruan `pareto_medium_best.txt` |
| `submission_medium.py` | Vlerësim zyrtar dhe krijim i `submission_medium.json` |
| **Hard** | |
| `gen_hard_cliques.py` | Algoritmi me klika, shkruan `pareto_hard_cliques.txt` |
| `submission_hard.py` | Vlerësim zyrtar dhe krijim i `submission_hard.json` |

## Si ekzekutohet

Nevojiten Python 3.10+ dhe paketat e vlerësuesit zyrtar (`numpy`, `torch`, `pygmo`, `loguru`).

Vlerësimi i zgjidhjeve të gatshme:

```
python submission_easy_improved.py
python submission_medium.py
python submission_hard.py
```

Rigjenerimi i zgjidhjeve:

```
python improve_easy.py 150 submission_easy.json
python medium_points.py 200
python gen_hard_cliques.py data/spoc3/torso/hard.gr pareto_hard_cliques.txt
```

## Burimi

Repo zyrtare e sfidës: https://github.com/esa/SpOC3
