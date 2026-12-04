# Torso Decompositions (SpOC 3)

Ky është projekti im për lëndën Design and Analysis of Algorithms (DAA). Projekti bazohet në sfidën Torso Decompositions të ESA-s (SpOC 3, GECCO 2024).

## Problemi

Në këtë projekt punojmë me grafe të padrejtuara. Qëllimi është të gjejmë një renditje të kulmeve që krijon një torso sa më të madhe dhe me gjerësi sa më të vogël.

Gjatë eliminimit të një kulmi, fqinjët e tij që kanë mbetur lidhen mes vete. Kjo vazhdon sipas renditjes së përcaktuar.

Për secilin graf kemi përdorur qasje të ndryshme për të gjetur zgjidhje sa më të mira.

## Qasjet e përdorura

- **Easy:** Neuroevolution dhe kërkim lokal për përmirësimin e zgjidhjeve.
- **Medium:** Neuroevolution dhe algoritmi Min-Degree.
- **Hard:** Analiza e strukturës së grafit dhe përdorimi i klikave për të gjetur zgjidhje më të mira.

## Rezultatet

Të gjitha rezultatet janë kontrolluar me vlerësuesin zyrtar `esa_evaluator.py`.

- **Easy:** -1,828,612
- **Medium:** -1,624,683
- **Hard:** -5,421,930

## Skedarët kryesorë

| Skedari | Përshkrimi |
|---|---|
| `esa_evaluator.py` | Vlerësuesi zyrtar |
| `torso.py` | Funksionet ndihmëse |
| `data/spoc3/torso/` | Grafet easy, medium dhe hard |
| `neuroevolution_easy.py` | Algoritmi për grafikun easy |
| `neuroevolution_medium.py` | Algoritmi për grafikun medium |
| `gen_hard_cliques.py` | Algoritmi për grafikun hard |
| `submission_easy_improved.py` | Krijimi i dorëzimit për easy |
| `submission_medium.py` | Krijimi i dorëzimit për medium |
| `submission_hard.py` | Krijimi i dorëzimit për hard |

## Si ekzekutohet

Për ekzekutimin e projektit nevojitet Python 3.10+ dhe paketat e përdorura nga vlerësuesi.

Shembull:

```bash
python submission_easy_improved.py
python submission_medium.py
python submission_hard.py

## Burimi

Projekti bazohet në sfidën zyrtare të ESA-së:

- GitHub: https://github.com/esa/SpOC3
- Eventi: SpOC 3 – GECCO 2024
