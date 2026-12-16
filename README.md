# QEC Decoder Benchmark

An independent quantum error-correction project built from first principles, exploring stabiliser codes, noisy syndrome extraction, and decoding (inc. MWPM). The project aims to investigate decoder performance under noise-model mismatch, using established tools such as Stim and PyMatching for cross-checks and larger-scale experiments.

## Research Question

How does logical error rate change when a decoder's assumed noise model differs from the true physical noise? In particular, how sensitive is MWPM decoding to incorrect estimates of data-qubit and measurement error rates?

## Implemented

- **State-vector simulator:** quantum gates, measurement, and ancilla reset. 3 bit repitition code
- **Stabiliser simulator:** representation and manipulation of stabiliser states and operators.
- **3-qubit repetition code:** bit-flip noise, syndrome extraction, decoding, and logical-error-rate estimation.
- **9-qubit Shor code:** stabiliser definitions, phenomoligical Pauli noise, physical error tracking, syndrome extraction, and decoding experiments.
- **Toric code:** Memory experiment with stabiliser structure and space-time matching-based decoding, extending the project to a topological QECC. Phenomological Pauli noise. Threshold estimation.
- **Unrotated surface code:** Memory experiments with stabiliser structure and space-time matching-based decoding and phenomological noise. Threshold estimation.
- **Repeated syndrome extraction:** multiple noisy measurement rounds, detector-event generation, and space-time decoding.
- **MWPM decoding:** construction of weighted matching graphs and integration with PyMatching.

## Experiments
- Investigated the effects of physical bit-flip noise and syndrome-measurement noise on decoding performance.

**Estimated threshold of surface code under phenomological noise (~3.8%)**

  <!-- ![Surface code logical error rate depolarising noise](figs/surface/depol_threshold/loglog.png) -->


  <img src="figs/surface/depol_threshold/loglog.png" alt="Surface code logical error rate depolarising noise" width="600"/>

  *Noise model used: phenomological depolarising: $p_X = p_Y = p_Z = p/3, p_M = p$*

**Estimated threshold of surface code under phenomological bit-flip noise (~3%)**


  <img src="figs/surface/bitflip_threshold/loglog.png" alt="Surface code logical error rate bitflip" width="600"/>

  *Noise model used: phenomological bitflip: $p_X = p, p_Y = p_Z =0, p_M = p$*


  <!-- ![Repetition-code logical error rate](figs/surface/bitflip_threshold/loglog.png) -->



This matches the threshold found numerically in the following sources: 
- Wang, C, J. Harrington, and J. Preskill (2003), “Confinement-Higgs transition in a disordered gauge theory and the accuracy threshold for quantum memory,” Annals of Physics 303, 31–58.
- Barbara M. Terhal (2015), "Quantum Error Correction for Quantum Memories," Rev. Mod. Phys. 87, 307 



 ### **Investigated degredation in successful decoding under incorrect noise assumptions**

- **Incorrect measurement probability**
  
  ![Measurement mismatch](figs/surface/measurement_noise/measurement_mismatch_ratio.png)
  *Above image shows ratio of $(p_{true}, p_{assumed}) = (p x, px) : (px, p)$. Per point, we vary only the assumed noise to remove deviations caused by changes in actual noise.*

  ![Measurement Variation](figs/surface/measurement_noise/measurement_varying_assumed_ratio.png)
  *Keep the true noise fixed and vary only the assumed noise. This has no saturation problem, because the physical noise never changes. Measures what you'd expect a real calibration error to cost.*

- **Homogenous noise vs difference between bulk and boundaries**

  ![Distribution mismatch](figs/surface/hetrogenous_noise/boundary_mismatch_ratio.png)
  *Above image shows ratio of $(p_{true}, p_{assumed}) = (p x, px) : (px, p)$. Per point, we vary only the assumed noise to remove deviations caused by changes in actual noise.*

  ![Distribution Variation](figs/surface/hetrogenous_noise/hetrogenous_varying_assumed_ratio.png)
  *Keep the true noise fixed and vary only the assumed noise. This has no saturation problem, because the physical noise never changes. Measures what you'd expect a real calibration error to cost.*


Analysis
Measurement
1. Matched versus ignorant - below 1 there is a smaller difference @0.1 with 1-ratio @ around 1-3e-2. Above x=1 the ratio climbs quickly to 3-5 for x-10. Climbs faster for lower p. Ratio begins to fall again for d=9
2. calibration: for each d 3 separate lines (p's) as expected. Roughly symmetrical with x>1 a bit higher. for d=9, x=10 logical error rates as high as 4x for x=1. Lower as d increases as expected.
3. Overall for both these i would expect somewhat lower effect as lots time and space matchings often are somewhat independent. (not really but effectively)

homogenous

4. Matched versus ignorant. This time ratios much higher for x<1. Up to 4 for d=5, 3 for d=9. low ratios for x>1. Initially rises then falls as probs get close to saturation
5. calibration: also significant rises, especially for x>1. up to 4 times higher for x=10. Slightly lower for x<1

## Validation

- Compared the single-round repetition-code logical error rate against the analytical majority-vote result:

  $$ P_L = 3p^2 - 2p^3 $$

  ![Repetition-code logical error rate](figs/three_bit/3bit_px.png)

- Ensured all decoding results fell within code space (with addition of final perfect syndrome measurement)
- Compared against similar experiments for unrotated surface code using stim


## In Progress

- Benchmarking decoding performance under noise-model mismatch.
- Cross-checking custom implementations against established decoding tools.
- Extending experiments to compare code families and noise assumptions.


## Repository Structure

- `state_sim/` - state-vector simulation.
- `stabilizer_sim/` - stabiliser simulation.
- `experiments/` - notebooks running experiments including threshold estimation.
- `report/` - research notes, analysis, and results.
- `figs/` - figures generated by experiments.

## Project Direction

The next stage is to continue establishing how decoding performance degrades under noise-model mismatch. Aiming to build a reproducible benchmark with clearly defined metrics, controlled experiments, and comparisons against established decoding methods. 
- Implement circuit-level noise aligning with standards uning in these experiments (state preperation, gate noise)
- Implement SD6 noise e.g. from https://arxiv.org/pdf/2108.10457