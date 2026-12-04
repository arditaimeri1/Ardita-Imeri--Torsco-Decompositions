# Torso Decompositions (SpOC 3)

Projekt për lëndën DAA, bazuar në sfidën Torso Decompositions të ESA-s (SpOC 3, GECCO 2024).

## Problemi

Jepet një graf i padrejtuar me n nyje. Zgjidhja është një permutacion i nyjeve dhe një numër t. Nyjet eliminohen sipas permutacionit, dhe n − t nyjet e fundit formojnë torson. Dy objektivat janë torso sa më e madhe dhe gjerësia (maksimumi i skajeve dalëse brenda torsos) sa më e vogël. Për çdo graf dorëzohen deri në 20 zgjidhje, dhe fronti Pareto vlerësohet me hypervolume.

## Rezultatet

Të gjitha rezultatet janë kontrolluar me vlerësuesin zyrtar `esa_evaluator.py`. Për grafin easy arrita -1,828,612, afër top score-it -1,829,919. Për medium arrita -1,624,683, ndërsa për hard -5,421,930, ku top score është -5,493,062. Te hard rezultati u përmirësua shumë (nga -4.99M) kur zbulova që grafi përbëhet nga tri klika të mëdha, dhe te easy dhe medium zgjidhjet e neuroevolution-it u përmirësuan me kërkim lokal dhe min-degree.

## Qasja

**Hard:** Grafi ka tri klika me 500, 400 dhe 300 nyje. Për çdo gjerësi që dua të arrij, heq nga klikat nyjet me më pak fqinjë jashtë tyre, pastaj pjesën tjetër e eliminoj me min-degree.

**Easy:** Nis nga zgjidhjet e neuroevolution-it dhe zhvendos nyje nga prefiksi në torso, për sa kohë gjerësia nuk rritet. Kështu t zvogëlohet.

**Medium:** Nga permutacionet e neuroevolution-it marr të gjitha pikat e mundshme (f, t), shtoj pika nga min-degree dhe zgjedh 20 më të mirat.

## Skedarët

- `esa_evaluator.py`: vlerësuesi zyrtar
- `torso.py`: leximi i grafit dhe funksione ndihmëse
- `neuroevolution_easy.py`, `neuroevolution_medium.py`: neuroevolution
- `improve_easy.py`, `torso_easy.py`: kërkimi lokal për easy
- `medium_points.py`: pikat për medium
- `gen_hard_cliques.py`: zgjidhja për hard
- `submission_easy_improved.py`, `submission_medium.py`, `submission_hard.py`: vlerësimi dhe krijimi i skedarëve për dorëzim

## Ekzekutimi

```
python submission_easy_improved.py
python submission_medium.py
python submission_hard.py
```

## Rigjenerimi i zgjidhjeve

Skedarët me zgjidhje mund të krijohen përsëri me këto komanda:

```
python improve_easy.py 150 submission_easy.json
python medium_points.py 200
python gen_hard_cliques.py data/spoc3/torso/hard.gr pareto_hard_cliques.txt
```

- `improve_easy.py` nis nga zgjidhjet e neuroevolution-it në `submission_easy.json` dhe shkruan `pareto_easy_improved.txt`. Numri 150 është sa sekonda kërkon për çdo pikë.
- `medium_points.py` lexon `results/pareto_medium.txt` dhe shkruan `pareto_medium_best.txt`. Numri 200 është sa herë provohet min-degree.
- `gen_hard_cliques.py` shkruan `pareto_hard_cliques.txt`. Nuk ka rastësi dhe jep gjithmonë të njëjtin rezultat.

Pastaj ekzekuto `submission_*.py` për vlerësimin dhe skedarët JSON.

## Burimi

Repo zyrtare e sfidës: https://github.com/esa/SpOC3
