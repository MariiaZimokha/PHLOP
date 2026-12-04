```
================================================================================================
PHLOP no-video (Cond-T) vs with-video (Cond-V) — test split, excl. `unknown` bucket
================================================================================================
model      cfg   phys |  V(all)  T(all) |     V*     T*  Δ=V*-T*  T*/V*
-----------------------------------------------------------------------
smolvlm    base  none |   0.329   0.300 |  0.246  0.213    0.033  0.867
smolvlm    base  phys |   0.329   0.295 |  0.246  0.208    0.039  0.843
smolvlm    full  none |   0.844   0.440 |  0.824  0.370    0.454  0.449
smolvlm    full  phys |   0.883   0.389 |  0.869  0.314    0.555  0.361
internvl3  base  none |   0.240   0.178 |  0.146  0.076    0.070  0.523
internvl3  base  phys |   0.227   0.204 |  0.131  0.106    0.026  0.805
internvl3  full  none |   0.842   0.726 |  0.823  0.693    0.130  0.842
internvl3  full  phys |   0.912   0.849 |  0.901  0.831    0.070  0.922
qwen2vl    base  none |   0.226   0.191 |  0.131  0.091    0.040  0.693
qwen2vl    base  phys |   0.178   0.248 |  0.076  0.155   -0.079  2.032
qwen2vl    full  none |   0.516   0.378 |  0.457  0.301    0.155  0.660
qwen2vl    full  phys |   0.640   0.498 |  0.596  0.436    0.160  0.732

V* / T* = accuracy excluding the degenerate `unknown` bucket.
Δ = V* - T* is the marginal contribution of the video. T*/V* is the fraction
of with-video accuracy that is recoverable with NO video (text/hints only).

================================================================================================
Per-type text-solvability of FINE-TUNED (full) models — Cond-T accuracy (no video)
Flagged [LEAK] when Cond-T (with-physics, full) >= 0.50
================================================================================================
question_type                        n | SmolVLM2 InternVL Qwen2-VL   mean  flag
--------------------------------------------------------------------------------
direction_reversal                 238 |    0.895    0.903    0.903  0.901  [LEAK]
four_hop_causation                  56 |    0.929    1.000    0.482  0.804  [LEAK]
stationary_duration               1319 |    0.540    0.998    0.785  0.774  [LEAK]
collision_presence                1978 |    0.771    0.710    0.691  0.724  [LEAK]
friction_scaling                  1114 |    0.157    1.000    1.000  0.719  [LEAK]
indirect_causation                  67 |    0.134    1.000    0.940  0.692  [LEAK]
newtons_second_law                1367 |    0.688    1.000    0.378  0.689  [LEAK]
velocity_scaling                  1102 |    0.001    1.000    0.949  0.650  [LEAK]
apparent_contradiction            1076 |    0.029    1.000    0.846  0.625  [LEAK]
energy_analysis_taxonomy           341 |    0.073    1.000    0.789  0.621  [LEAK]
property_competition                36 |    0.306    1.000    0.500  0.602  [LEAK]
mass_ratio                         212 |    0.024    0.948    0.811  0.594  [LEAK]
temporal_consistency               188 |    0.000    1.000    0.574  0.525  [LEAK]
friction_coefficient_comparison    682 |    0.000    0.978    0.554  0.511  [LEAK]
stationary_start_time             1326 |    0.210    0.883    0.401  0.498  
rolling_detection                 1979 |    0.307    0.797    0.290  0.464  
fastest_object                    1196 |    0.196    0.972    0.222  0.463  
shape_distribution                1355 |    0.314    1.000    0.005  0.440  
object_count                      1983 |    0.422    0.878    0.006  0.435  
momentum_conservation              819 |    0.020    0.424    0.861  0.435  
friction_comparison               1947 |    0.081    0.904    0.228  0.404  
relative_velocity_magnitude        150 |    0.000    0.760    0.007  0.256  
event_sequence                      52 |    0.115    0.558    0.058  0.244  
stopped_objects_count             1981 |    0.422    0.180    0.042  0.215  
relative_velocity_decision          71 |    0.014    0.507    0.042  0.188  

Empirically text-solvable templates (mean Cond-T of full+physics models >= 0.50):
   direction_reversal                mean Cond-T = 0.901
   four_hop_causation                mean Cond-T = 0.804
   stationary_duration               mean Cond-T = 0.774
   collision_presence                mean Cond-T = 0.724
   friction_scaling                  mean Cond-T = 0.719
   indirect_causation                mean Cond-T = 0.692
   newtons_second_law                mean Cond-T = 0.689
   velocity_scaling                  mean Cond-T = 0.650
   apparent_contradiction            mean Cond-T = 0.625
   energy_analysis_taxonomy          mean Cond-T = 0.621
   property_competition              mean Cond-T = 0.602
   mass_ratio                        mean Cond-T = 0.594
   temporal_consistency              mean Cond-T = 0.525
   friction_coefficient_comparison   mean Cond-T = 0.511

================================================================================================
Physics-hint leakage: Cond-T(full, +physics) - Cond-T(full, no physics), excl unknown
================================================================================================
  SmolVLM2    no-phys T*=0.370  +phys T*=0.314  Δ(hint)=-0.057
  InternVL3   no-phys T*=0.693  +phys T*=0.831  Δ(hint)=+0.138
  Qwen2-VL    no-phys T*=0.301  +phys T*=0.436  Δ(hint)=+0.135

================================================================================================
Metric hygiene: raw vs answerable (excl unknown) vs video-required
(video-required also drops the 14 text-solvable templates). CondT on the
video-required set is the RESIDUAL leak that a fixed filter cannot remove.
================================================================================================
model      cfg   phys |  V_raw  V_answ  V_vreq  T_vreq
------------------------------------------------------
smolvlm    base  none |   32.9    24.6    14.7    12.2
smolvlm    base  phys |   32.9    24.6    14.5    12.2
smolvlm    full  none |   84.4    82.4    70.1    29.4
smolvlm    full  phys |   88.3    86.9    77.8    26.4
internvl3  base  none |   24.0    14.6     2.8     0.0
internvl3  base  phys |   22.7    13.1     6.9     5.9
internvl3  full  none |   84.2    82.3    72.9    50.6
internvl3  full  phys |   91.2    90.1    87.6    75.0
qwen2vl    base  none |   22.6    13.1    11.4     6.0
qwen2vl    base  phys |   17.8     7.6     7.2    13.1
qwen2vl    full  none |   51.6    45.7    27.1    13.9
qwen2vl    full  phys |   64.0    59.6    36.1    20.4

```
