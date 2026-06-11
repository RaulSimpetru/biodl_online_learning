"""A spiking, NEST-native deviation (surprise) teacher -- after Emma's design.

Emma's ``SpikingDeviationTeacher`` keeps a fast (tau~5) and slow (tau~80) low-pass
trace of each input and emits a graded signal D when they diverge (i.e. the input
distribution just changed). This is the fully-spiking NEST version:

  * per-input ONSET detector  = iaf with fast excitation + slow inhibition
    (fires on a rate increase: fast trace leads the slow one)
  * per-input OFFSET detector = slow excitation + fast inhibition (fires on a
    rate decrease)
  * a POOL neuron sums both banks -> its firing rate is the graded deviation D.

Sustained input cancels (steady-state E == I, by construction), so the detectors
only respond to *changes* -- a label-free surprise signal that can gate plasticity
in the dynaple student. Standard NEST neurons (no dynaple needed for the teacher).
"""

from __future__ import annotations

import nest

_NRN = {"tau_m": 10.0, "C_m": 250.0, "V_th": -55.0, "V_reset": -70.0,
        "E_L": -70.0, "t_ref": 2.0}


class DeviationTeacher:
    """Spiking surprise detector over a bank of input spike sources."""

    def __init__(self, sources, tau_fast=5.0, tau_slow=80.0, w_exc=500.0,
                 w_pool=200.0):
        """``sources`` is a NEST NodeCollection of n input spike emitters
        (e.g. parrot_neuron). One onset + one offset detector per source."""
        self.n = len(sources)
        w_inh = w_exc * tau_fast / tau_slow  # steady-state balance: only transients pass

        # onset: fast excitation, slow inhibition
        self.onset = nest.Create("iaf_psc_exp", self.n,
                                 {**_NRN, "tau_syn_ex": tau_fast, "tau_syn_in": tau_slow})
        nest.Connect(sources, self.onset, "one_to_one", {"weight": +w_exc})
        nest.Connect(sources, self.onset, "one_to_one", {"weight": -w_inh})

        # offset: slow excitation, fast inhibition
        self.offset = nest.Create("iaf_psc_exp", self.n,
                                  {**_NRN, "tau_syn_ex": tau_slow, "tau_syn_in": tau_fast})
        nest.Connect(sources, self.offset, "one_to_one", {"weight": +w_inh})
        nest.Connect(sources, self.offset, "one_to_one", {"weight": -w_exc})

        # pool -> graded deviation D = pool firing rate
        self.pool = nest.Create("iaf_psc_exp", 1, {**_NRN, "tau_syn_ex": 3.0, "tau_m": 15.0})
        nest.Connect(self.onset, self.pool, "all_to_all", {"weight": w_pool})
        nest.Connect(self.offset, self.pool, "all_to_all", {"weight": w_pool})

        # record the detector bank (the deviation signal) + the pool
        self.sr_detectors = nest.Create("spike_recorder")
        nest.Connect(self.onset, self.sr_detectors)
        nest.Connect(self.offset, self.sr_detectors)
        self.sr_pool = nest.Create("spike_recorder")
        nest.Connect(self.pool, self.sr_pool)

    def detector_spike_times(self):
        import numpy as np
        return np.asarray(self.sr_detectors.get("events")["times"])

    def pool_spike_times(self):
        import numpy as np
        return np.asarray(self.sr_pool.get("events")["times"])
