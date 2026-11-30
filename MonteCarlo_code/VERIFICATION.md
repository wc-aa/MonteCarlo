# Verification of the reference outputs

Every script that has a reference terminal output (`.out`) was run again in a clean copy of its
chapter folder, with Python 3.13, NumPy 2.5, SciPy 1.18 and matplotlib 3.11, on a 2-core Linux
machine that ran two or three scripts at the same time (so the times are only indicative).

* **identical**: the new terminal output matches the reference text exactly.
* **same numbers**: every number matches; only lines that report wall-clock times, compiler
  warnings or "Figure saved" notices differ.

Some book scripts redraw their figure from CSV files when run without arguments (for example
`rl_8_1_gemc_lj_book.py`); their simulation runs (`run T`) were also repeated and are listed
separately. All runs finished with exit code 0.

| Chapter | Script | Time (s) | Result |
|---|---|---|---|
| 01 | `toolbox_ensemble_fluctuations.py` | 1.4 | identical |
| 01 | `toolbox_ergodicity_sampling.py` | 2.1 | identical |
| 01 | `toolbox_maxwell_relations.py` | 0.0 | identical |
| 01 | `toolbox_microstate_counting.py` | 1.1 | identical |
| 01 | `toolbox_piston_work.py` | 0.0 | identical |
| 02 | `rl_2_1_ising_2d_onsager_book.py` | 182.4 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 02 | `rl_2_2_lennard_jones_nvt_rdf_book.py` | 206.5 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 02 | `toolbox_gcmc_ideal_gas.py` | 1.0 | identical |
| 02 | `toolbox_ising_2d.py` | 1.1 | identical |
| 02 | `toolbox_metropolis_1d.py` | 1.3 | identical |
| 02 | `toolbox_npt_volume_move.py` | 0.2 | identical |
| 02 | `toolbox_semigrand_binary.py` | 0.0 | identical |
| 03 | `rl_3_1_hard_spheres_gcmc_book.py` | 724.2 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 03 | `rl_3_2_ising_1d_book.py` | 878.9 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 03 | `toolbox_gcmc_hard_spheres.py` | 0.2 | identical |
| 03 | `toolbox_hard_spheres_nvt.py` | 6.7 | identical |
| 03 | `toolbox_ideal_gas_ensembles.py` | 2.5 | identical |
| 03 | `toolbox_ising_1d_2d.py` | 9.0 | identical |
| 03 | `toolbox_lattice_gas_2d.py` | 59.0 | identical |
| 03 | `toolbox_widom_ideal_gas.py` | 2.6 | identical |
| 04 | `toolbox_acsf_descriptors.py` | 0.0 | identical |
| 04 | `toolbox_bonded_potentials.py` | 1.9 | identical |
| 04 | `toolbox_coulomb_ewald_real.py` | 2.4 | identical |
| 04 | `toolbox_lennard_jones_cutoff.py` | 8.8 | identical |
| 04 | `toolbox_lj_combining_rules.py` | 0.0 | identical |
| 04 | `toolbox_water_models.py` | 0.0 | identical |
| 05 | `toolbox_dla_fractal.py` | 6.9 | identical |
| 05 | `toolbox_pbc_mic_cubic.py` | 0.2 | identical |
| 05 | `toolbox_pbc_rhombic_dodecahedron.py` | 0.1 | identical |
| 05 | `toolbox_pbc_triclinic.py` | 0.1 | identical |
| 05 | `toolbox_pbc_truncated_octahedron.py` | 0.2 | identical |
| 05 | `toolbox_periodic_lattice_elasticity.py` | 0.2 | identical |
| 05 | `toolbox_slit_pore.py` | 0.2 | identical |
| 05 | `toolbox_spherical_cavity.py` | 0.2 | identical |
| 05 | `toolbox_unwrapping_rg.py` | 1.9 | identical |
| 06 | `rl_6_1_6_2_numbers.py` | 79.8 | reference output updated: the previous file predated the v7.6 correction of s2 (displacement frozen in production); the new output reproduces rl_6_numbers.json, the numbers quoted in the book |
| 06 | `rl_6_2_fig_6_17_run_140000.py` | 41.8 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 06 | `rl_6_3_wolf_vs_ewald_book.py` | 1323.4 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 07 | `rl_pivot_vs_reptation.py` | 112.9 | same numbers except the two CPU-cost columns (microseconds per attempt), which depend on the machine; reference output kept |
| 07 | `rl_real_chain_good_solvent.py` | 826.6 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 07 | `toolbox_cbmc_growth.py` | 138.2 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 07 | `toolbox_chain_observables.py` | 32.6 | identical |
| 07 | `toolbox_ideal_chains.py` | 2.6 | identical |
| 07 | `toolbox_local_moves.py` | 366.2 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 07 | `toolbox_ris_chain.py` | 2.9 | identical |
| 07 | `toolbox_rosenbluth_growth.py` | 33.7 | identical |
| 08 | `rl_8_1_gemc_lj_book.py` | 1.5 | identical |
| 08 | `rl_8_1_gemc_lj_book.py run 0.85` | 1293.0 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 08 | `rl_8_1_gemc_lj_book.py run 1.00` | 1276.0 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 08 | `rl_8_1_gemc_lj_book.py run 1.10` | 1244.0 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 08 | `toolbox_gemc_ideal_gas_test.py` | 19.8 | identical |
| 08 | `toolbox_reweighting_overlap.py` | 2.0 | identical |
| 08 | `toolbox_widom_hard_spheres.py` | 31.9 | identical |
| 09 | `donnan_mean_field.py` | 1.9 | identical |
| 09 | `rl_9_1_polyelectrolyte_book.py` | 13.3 | identical |
| 09 | `rl_9_2_donnan_book.py` | 16.5 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 09 | `rl_9_3_gel_pore_book.py` | 241.5 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 09 | `toolbox_cphmc_acceptance.py` | 2.1 | identical |
| 09 | `toolbox_joint_distribution.py` | 1.7 | identical |
| 09 | `toolbox_ncmc_switching.py` | 7.0 | identical |
| 09 | `toolbox_titration_sites.py` | 1.7 | identical |
| 10 | `check_s4.py` | 227.8 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 10 | `rl_10_1_zgb_book.py` | 361.0 | identical |
| 10 | `rl_10_2_ads_des_diff_book.py` | 908.7 | identical |
| 10 | `rl_10_5_diffusion_book.py` | 41.7 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 10 | `rl_10_6_nh3_oxidation_book.py` | 1035.2 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 10 | `rl_10_7_sos_growth_book.py` | 1218.1 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 10 | `toolbox_kmc_engine.py` | 1.8 | identical |
| 10 | `toolbox_neb_dimer.py` | 25.7 | identical |
| 10 | `toolbox_rate_sensitivity.py` | 0.9 | identical |
| 11 | `rl_11_1_haber_null_particles_book.py` | 97.6 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 11 | `rl_11_4_haber_rxnpt_book.py` | 905.9 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 11 | `rl_11_4_reactive_gibbs_book.py` | 348.5 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 11 | `rl_11_4_rx_cfc_book.py` | 2593.7 | same numbers; only timing, warning or 'Figure saved' lines differ |
| 11 | `toolbox_acceptance_ess.py` | 2.4 | identical |
| 11 | `toolbox_dimerization.py` | 2.6 | identical |
| 11 | `toolbox_expanded_ensemble.py` | 3.3 | identical |
| 11 | `toolbox_isomerization.py` | 3.3 | identical |
| 11 | `toolbox_reactive_weight.py` | 3.3 | identical |
| 11 | `toolbox_reversible_graphs.py` | 15.3 | identical |
| 12 | `rl_12_1_bet_book.py` | 696.6 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 12 | `rl_12_2_lattice_gas_coexistence_book.py` | 2093.5 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 12 | `toolbox_block_errors.py` | 0.9 | identical |
| 12 | `toolbox_density_profile.py` | 0.8 | identical |
| 12 | `toolbox_excess_fluctuations.py` | 1.2 | identical |
| 12 | `toolbox_landscape_kelvin.py` | 2.4 | identical |
| 12 | `toolbox_langmuir_gcmc.py` | 10.9 | identical |
| 12 | `toolbox_pressure_fugacity.py` | 1.0 | identical |
| 12 | `toolbox_steele_wall.py` | 0.8 | identical |
| 12 | `toolbox_three_state_mixture.py` | 6.9 | identical |
| 12 | `toolbox_tmmc_exact.py` | 17.6 | identical |
| 13 | `toolbox_bar_exp.py` | 9.2 | identical |
| 13 | `toolbox_crooks_bar.py` | 16.5 | identical |
| 13 | `toolbox_double_well_mixing.py` | 7.9 | identical |
| 13 | `toolbox_gcncmc_insertion.py` | 14.7 | identical |
| 13 | `toolbox_hmc_double_well.py` | 9.4 | identical |
| 13 | `toolbox_jarzynski_trap.py` | 14.9 | identical |
| 13 | `toolbox_ncmc_alchemical.py` | 18.3 | identical |
| 13 | `toolbox_ncmc_trap.py` | 10.5 | identical |
| 13 | `toolbox_ness_particle.py` | 76.6 | identical |
| 13 | `toolbox_quench_ising.py` | 14.4 | identical |
| 13 | `toolbox_umbrella_wham.py` | 3.3 | identical |
| 13 | `toolbox_validation_harness.py` | 23.7 | identical |
| 13 | `toolbox_verlet_euler.py` | 2.3 | identical |
| 14 | `rl_14_1_pimc_estimators_book.py` | 146.9 | same numbers (run with the translated modules, whose messages are now in English; reference output updated) |
| 14 | `toolbox_afqmc_sign.py` | 74.5 | identical |
| 14 | `toolbox_dmc_bare.py` | 34.1 | identical |
| 14 | `toolbox_dmc_guided.py` | 45.8 | identical |
| 14 | `toolbox_fixed_node.py` | 15.7 | identical |
| 14 | `toolbox_nqs_vmc.py` | 20.1 | identical |
| 14 | `toolbox_pimc_bosons.py` | 10.2 | identical |
| 14 | `toolbox_pimc_staging.py` | 15.2 | identical |
| 14 | `toolbox_validation_harness.py` | 56.9 | identical |
| 14 | `toolbox_vmc_harmonic.py` | 9.6 | identical |
| 14 | `toolbox_vmc_helium.py` | 41.6 | identical |
| 14 | `toolbox_zero_point.py` | 41.8 | identical |
| 15 | `toolbox_coupled_decoupled_cbmc.py` | 17.7 | identical |
| 15 | `toolbox_fragment_cbmc.py` | 18.7 | identical |
| 15 | `toolbox_frozen_energy_audit.py` | 2.5 | identical |
| 15 | `toolbox_gibbs_ensemble.py` | 5.5 | identical |
| 15 | `toolbox_md_mc_boundary.py` | 16.5 | identical |
| 15 | `toolbox_raspa_porous_gcmc.py` | 146.6 | identical |
| 15 | `toolbox_reservoir_conventions.py` | 2.0 | identical |
| 15 | `toolbox_translator_harness.py` | 18.2 | identical |
