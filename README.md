# Fly Jumpshot

I taught a simulated fruit fly to shoot a basketball using a network built from real fly brain wiring. You can watch it learn, move the ball and see which neurons light up as it takes the shot.

![The fly swoops down, grabs the ball and shoots, with its brain activity underneath](docs/fly-jumpshot.webp)

## Give it a go

Run `npm run serve` with Node 22 or newer and [open the court](http://127.0.0.1:8080/). Nothing to install.

Click **Watch it learn** to see five stages of the same run. Drag the ball to try a different starting spot or hit **Replay** for a second look at half speed.

## How it learned

At first it flew away from the ball. Then it figured out how to pick it up and wouldn’t let go.

The fly learned by trial and error, with rewards for getting closer, picking up the ball and scoring. It learned without any examples from a solver. I picked it from several runs and kept practising by making small tweaks and trying the same shots again. The final fly scored on [456 of 500 fresh starts (91.2%)](results/fly/).

The connections between groups of neurons and the muscle groups they reach come from a map of a fruit fly’s nervous system. I simplified the wiring, gave the fly 26 inputs about its surroundings and its body and made up the flight controls. The hoop checks whether the ball fits as it crosses on the way down. There’s no bounce off the rim.

An ordinary neural network learns this at least as well. I used fly wiring because it’s fun.

[The serious version](docs/CONFIRMATION.md)

## License

Code and trained parameters use the [MIT licence](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and retains its **Creative Commons Attribution 4.0 International (CC-BY 4.0)** licence.

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18), 5504–5526 (2026). Data: <https://male-cns.janelia.org/>
