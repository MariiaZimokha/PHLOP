# PHLOP taxonomy label audit (train split, tier 1 + partial tier 3)

Data: `zimmari-ai/phlop`, train split (320 shards, 16,000 scenes, 9.63M object-frames,
63,762 objects, 7,758 collision events). Labels were replayed from the stored per-frame
states using the repo's `PhysicsEngine` (`phlop/physics_engine.py`) and the stateful logic
of `PhysicsTaxonomy` (`phlop/taxonomy.py`). Scripts: `extract.py`, `analyze.py`,
`analyze2.py`, `analyze4.py`, `tier3.py`, `analyze_video.py`, `final_checks.py`.

## 1. Labels are reproducible from stored states

| Label family | Replay agreement |
|---|---|
| Linear motion | 99.3% |
| State transition | 99.5% |
| Friction (cubes) | 100% |
| Rotation (balls) | 100% |
| Collision type | 99.7% |

Errors therefore come from the label rules and the stored states, not from inconsistent labelling.

## 2. Label shares

- Linear: Stationary 65.5%, Constant Velocity 27.6%, Decelerating 6.1%, Accelerating 0.85%.
- Friction (cubes): Friction Stop 91.5%, Sliding with Friction 7.0%.
- Rotation (balls): Rolling Motion 66.8%, Rolling with Slipping 15.2%, Pure Rotation 13.9%.

## 3. Problems found

1. **Objects below the floor.** The floor is at z = 0. 26.5% of object-frames have z < -5 cm;
   86% of scenes have at least one such object; 22% of objects are already below the floor at
   the first sample (2 ms). Some are launched upward to about 1 m.
2. **Labels for hidden objects.** Below-floor objects are essentially motionless and not
   visible in the video, yet 65% of their frames are labelled Stationary and 58% Friction Stop.
3. **"Friction Stop" is a rest label.** It fires whenever speed <= 0.05 m/s and acceleration
   is small (91.5% of cube frames; 99.3% of frames of cubes that never move).
4. **Alignment threshold is inert.** The friction alignment value is not normalised; it is
   always above 0.9 for Sliding labels, so the 0.90 cut-off never changes a label. Sliding
   decelerations are close to mu*g (median ratio 1.07).
5. **Moving camera.** 8,000 of 16,000 scenes have `follow_object: orbit`. Image motion there
   includes camera motion.
6. **Velocity vs. position (unresolved).** For cubes and cylinders, stored velocity matches the
   position change to numerical precision in typical frames. For balls, the mismatch is large
   (69% of ball frames differ by more than 0.05 m/s from the central difference of positions).
   Not explained by spin, and not by velocities being assigned to other objects (about 5% of
   ball mismatches match another object's motion).

## 4. Threshold sensitivity (share of labels that change)

| Perturbation | Share changed |
|---|---|
| Linear velocity threshold x0.5 / x2 | 0.32% / 0.71% |
| Linear acceleration threshold x0.5 / x2 | 0.11% / 0.07% |
| Rolling epsilon x0.5 / x2 | 3.5% / 2.1% |
| Rolling-vs-slipping velocity threshold x0.5 / x2 | 3.8% / 7.5% |
| Collision elastic/partial cut-offs moved | 18% |
| Collision, spin energy included (ball/cube pairs) | 7.4% |
| Friction alignment cut-off 0.80 / 0.95 | 0% |

## 5. Video check (fixed-camera sample: 71 scenes, 151 objects, 18.5k visible frames)

- JSON polygons align with the rendered video (median 0.14 px), so both come from the same render.
- Stationary-labelled frames show image motion above 1 px in 1.2% of cases.
- Fast objects (stored speed above 0.2 m/s): about 10% show no image motion above 1 px.
  Not yet checked by hand (tracking failure vs. real mismatch).
- A calibrated video speed was not obtained (per-scene px-per-metre fit failed).

## 6. Not done

- 500 Hz re-simulation (needs MJCF rebuild, including spawn heights that place objects under the floor).
- Camera compensation for orbit scenes.
- Human spot-check sheet (about 150 events).
