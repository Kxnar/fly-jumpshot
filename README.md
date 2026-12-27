# On the Acquisition of a Jump Shot by a Simulated Fruit Fly

[Read the interactive paper](https://kxnar.github.io/fly-jumpshot/)

![Lateral projection of a simulated fruit fly acquiring, transporting and releasing a basketball](docs/fly-jumpshot.webp)

*Figure 1. The fly releases the ball. The ball enters the basket.*

**Abstract.** We trained a simulated fruit fly to pick up a basketball and release it towards a horizontal hoop. The selected fly scored on [456 of 500 previously unseen starts (91.2%)](results/fly/).

## Reproduction

Run `npm run serve` with Node 22 or later and [open the paper](http://127.0.0.1:8080/). No installation is required.

## Method

The fly learned by trial and error without demonstrations. We selected one of six shortlisted runs on practice trials, then tested small changes to the controller from identical starting positions. The connections between cell types and the muscle groups they reach come from the MaleCNS wiring diagram. The sensory inputs, motor commands and basketball apparatus are model assumptions.

An ordinary neural network learns this task at least as well.

[The serious version](docs/CONFIRMATION.md)

## License

Code and trained parameters use the [MIT licence](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and retains its **Creative Commons Attribution 4.0 International (CC-BY 4.0)** licence.

> Berg, S. et al. [*Sexual dimorphism in the complete Drosophila male central nervous system connectome.*](https://doi.org/10.1016/j.cell.2026.08.015) **Cell** 189(18), 5504–5526.e15 (2026). Data: <https://male-cns.janelia.org/>

The bundled Latin Modern fonts use the [GUST Font License](web/fonts/GUST-FONT-LICENSE.TXT).
