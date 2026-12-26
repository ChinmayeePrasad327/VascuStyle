# Private nonhuman segmentation check

Run with the project environment from the repository root. Use a fresh alphanumeric name. Keep a single writer per directory. After interruption add --resume to the first command only after the process has exited. A completed summary blocks subsequent training.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -m vascustyle.phantom --run replay01
python -m vascustyle.phantom_check --run replay01
```

The second command requires the unmodified [SFU VascuSynth Group 1](https://vascusynth.cs.sfu.ca/Data.html) ZIP at data/raw/vascusynth/Group1.zip. Its SHA-256 is pinned in phantom_check.py. No extraction or fitting occurs. Open experiments/phantom/replay01/vascusynth.html offline. Keep the entire directory private, including weights and JSON.

The first command trains the existing baseline U-Net on 96 procedural trees using BCE and Dice with connectivity weight zero. Split-specific seed streams generate 20 validation and 24 held-out examples. Select by maximum validation clDice over eight epochs at threshold 0.5 and reload best.pt. This isolated arm has no human loader, clinical grade, GAN admission or clinical demo export. It leaves D1–D6 unchanged.

The second command takes one z maximum projection per volume, pads to 160 square and renders blurred square-root contrast, texture and noise. The proxy is projection > 20. This project-defined cutoff is inspired by the [README](https://vascusynth.cs.sfu.ca/Data_files/README.txt) example. Inputs and targets share a source. Projection can join unrelated branches. Inspect the orange misses and pink extras alongside topology errors. These checks cannot measure clinical utility, disease discrimination or human vessel accuracy.

Source and adapted projections for this noncommercial check are credited under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Keep notices and observe share-alike if distributing adaptations.

- Preet Jassi and Ghassan Hamarneh. VascuSynth: Vascular Tree Synthesis Software. Insight Journal, 2011.
- Ghassan Hamarneh and Preet Jassi. VascuSynth: Simulating Vascular Trees for Generating Volumetric Image data with Ground Truth Segmentation and Tree Analysis. Computerized Medical Imaging and Graphics 34(8), 605–616, 2010.
