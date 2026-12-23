# Galilean and relativistic algebraic QFT: manuscripts and supporting code

Manuscripts by Leonardo A. Pachón (guane Enterprises, R+D+I Unit, Medellín 050010, Colombia) on the algebraic structure of Galilean quantum field theory, on
its limit from the relativistic theory and, on the relativistic side, on the semiclassical coupling of
matter and geometry and the modular structure of horizons, together with the code that supports their
numerical statements.

These are preprints, and this repository is where they are posted. Corrections and comments are welcome at
leonardo@guane.com.co.

## Manuscripts

| | Title | Folder | Earlier version |
|---|---|---|---|
| I | [*Algebraic quantum kinematics: Galilean covariance with positive energy confines unequal-time commutation of canonical field algebras to null sets*](papers/I-algebraic-quantum-kinematics/algebraic_qkinematics.pdf) | [abstract, source](papers/I-algebraic-quantum-kinematics/) | [arXiv:2604.26267](https://arxiv.org/abs/2604.26267) (under another title; the text here replaces it) |
| II | [*Galilean Reeh–Schlieder obstruction in the vacuum and the thermal Reeh–Schlieder property*](papers/II-galilean-reeh-schlieder/QFTGalilei.pdf) | [abstract, source, code](papers/II-galilean-reeh-schlieder/) | [arXiv:2604.26271](https://arxiv.org/abs/2604.26271) (the text here adds, among other things, the interacting gases in traps) |
| III | [*Non-relativistic limit of the Klein–Gordon field on static spacetimes: stars, black-hole exteriors and gravitational atoms*](papers/III-newton-cartan-limit/newton_cartan_limit.pdf) | [abstract, source, code](papers/III-newton-cartan-limit/) | [arXiv:2604.26287](https://arxiv.org/abs/2604.26287) (III and IV together, before they were divided) |
| IV | [*Non-relativistic limit of Klein–Gordon nets on static spacetimes: the change of local type, thermal states and Galilean axioms*](papers/IV-nonrelativistic-nets/nonrelativistic_nets.pdf) | [abstract, source, code](papers/IV-nonrelativistic-nets/) | — |
| V | [*Which premises fix the semiclassical Einstein equations? Lovelock's theorem, renormalization freedom, the Newtonian normalization and the null Clausius identity*](papers/V-semiclassical-closure/semiclassical_closure.pdf) | [abstract, source](papers/V-semiclassical-closure/) | — |
| VI | [*Modular structure of local Rindler diamonds and horizon wedges: two-scale and exact Bisognano–Wichmann properties, observer algebras and crossed products*](papers/VI-horizon-modular-structure/horizon_modular.pdf) | [abstract, source](papers/VI-horizon-modular-structure/) | — |

A title opens the PDF. A folder opens on a page with the abstract and a BibTeX entry, and holds the LaTeX
source, its bibliography and, where a statement rests on a computation, the code. Where a manuscript has an
earlier version on arXiv, the last column links it; the text here is the current one.

### What each one does

- **I.** Asks whether local algebras of canonical fields can commute at unequal times in a Galilean theory. Boosts connect all pairs of events with the same non-zero time separation, so commutation at arbitrarily short time separations contradicts the canonical commutation relations. With positive energy the exceptional separations form a closed null set, bounded below by the quantum speed limits, and there are none for many-body systems with bounded pair interactions.
- **II.** Shows that the vacuum of a Galilean theory lacks the Reeh–Schlieder property, which asks for a vector both cyclic and separating, and when thermal states have it. The vacuum is neither cyclic nor separating for a bounded region at fixed time; for gases with pair potentials, Coulomb and other singular ones included, it is cyclic, and still not separating, for regions with temporal extent. Thermal states are cyclic and separating for time tubes under a criterion that ideal gases and interacting gases in traps satisfy.
- **III.** Takes the limit c → ∞ of the Klein–Gordon field on static stars and on black-hole exteriors, for one-particle operators and two-point functions. On stars the convergence is in norm, with the first relativistic correction to the levels; around a Schwarzschild black hole the hydrogen-like levels are limits of resonances, whose fine structure, width and exponential decay law are proved.
- **IV.** Takes the same limit for states and nets of local algebras. The vacuum converges on every Weyl operator, yet the local algebras change from type III₁ to type I. In flat space and on stars the correlations of separated regions vanish exponentially in c, and thermal states and their modular groups survive; in flat space the entanglement of separated regions vanishes exponentially too. It also states Galilean axioms on the limiting Newton–Cartan backgrounds.
- **V.** Determines which premises fix the semiclassical Einstein equations for a massive free field: how many renormalization parameters remain, which of them a Newtonian limit fixes, if a self-consistent family of solutions with that limit exists, and in what sense the null Clausius identity of horizon thermodynamics is a different closure, which leaves the cosmological constant to each solution.
- **VI.** Measures how far the vacuum modular group of a bounded diamond next to a horizon is from the boosts, with rates for every mass; proves the exact statement for a massive field on the wedge of de Sitter space; and gives the type II algebra of an accelerated observer there at leading order in G.

### How they fit together

<img src="series-map.svg" width="100%" alt="Map of the six manuscripts in three columns: I and II, Galilean theory; III and IV, the limit of infinite speed of light; V and VI, relativistic theory. II takes from I its facts on Bargmann representations. IV takes the Galilean axioms from I and II and the one-particle limits from III. V takes its Newtonian limit from III. V takes the local Rindler diamonds from VI, and VI the renormalized stress-energy tensor from V. V and VI quote I to IV to say what has no counterpart in the Galilean theory.">

An arrow means that the manuscript it reaches uses statements of the one it leaves; its label names the
main ones. An arrow that leaves or reaches a shaded column holds for both manuscripts in it.

### Reading order

I can be read alone. II uses its conventions for Galilean fields. III is independent of both, and IV
starts from the one-particle results of III and the axioms of I and II. V and VI treat gravity and
horizons: V takes the local Rindler diamonds from VI, and VI the renormalized stress-energy tensor from V;
the main results of each are proved without the other. V takes its Newtonian limit from III, and V and VI
quote I to IV to say which relativistic statements have no Galilean counterpart. Where a proof uses a
statement of another manuscript, the text says so.

## Supporting code

[`SUPPORT.md`](SUPPORT.md) lists every statement that rests on a computation, the script that supports
it and the output recorded when the manuscript was written. Statements proved in the text need no code
and are not listed.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
. .venv/bin/activate
make code   # reruns every script (about 15 minutes) and overwrites the recorded outputs; `git diff`
            # shows any change, and only printed run times should differ
make pdf    # compiles the manuscripts (latexmk with REVTeX 4.1)
make sums   # checks the files against SHA256SUMS
```

*Use of AI tools.* The code, scripts and README files in the public repository of this series, and drafts of parts of its manuscripts and of their proofs, were produced with the assistance of AI systems (Claude, Anthropic), under the direction of the author, who made all scientific decisions and takes full responsibility for the content.

## License

The code is under the Apache-2.0 license ([`LICENSE`](LICENSE), with
[`NOTICE`](NOTICE)); the text and figures of the manuscripts and the README files are
under CC BY 4.0 ([`LICENSE-text`](LICENSE-text)).

## Versions and citation

To cite a manuscript, use the BibTeX entry on the page of its folder: it gives the author, the title, the
folder and the DOI of this version of the repository, [10.5281/zenodo.25093698](https://doi.org/10.5281/zenodo.25093698). Each version is tagged and archived on Zenodo
with its own DOI. To cite the repository as a whole, see [`CITATION.cff`](CITATION.cff).
