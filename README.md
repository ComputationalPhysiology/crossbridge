# crossbridge

**crossbridge** is a Python library for simulating cardiac myofilament activation and crossbridge dynamics.

## The Mathematical Models
`crossbridge` implements several reduced-order models of cardiac myofilament activation
([RDQ18](docs/models/rdq18.md), [RDQ20-MF](docs/models/rdq20mf.md), [Land2017](docs/models/land2017.md),
[Lewalle2024](docs/models/lewalle2024.md), [Tewari2016](docs/models/tewari2016.md),
[Marzban2020](docs/models/marzban2020.md), [Musgrave2025](docs/models/musgrave2025.md), [Rice2008](docs/models/rice2008.md), [Tran2010](docs/models/tran2010.md)), all sharing a common interface so that a coupled electromechanics simulation can swap between them with minimal code
changes. See [docs/models](docs/models/index.md) for a description and reference for each model.

## Installation

You can install the base package and its dependencies using `pip`.

To install the library you can use pip:
```bash
python3 -m pip install crossbridge
```

To install with optional dependencies (for running demos, tests, or building docs):
```bash
python3 -m pip install "crossbridge[demos]"  # Installs scipy, matplotlib, gotranx, numba, zero-mech, etc.
python3 -m pip install "crossbridge[test]"   # Installs pytest and coverage tools
python3 -m pip install "crossbridge[docs]"   # Installs jupyter-book and sphinx plugins
python3 -m pip install "crossbridge[all]"    # Installs everything
```

### AI agent skill

crossbridge ships an [agent skill](https://agentskills.io) that helps you choose and run a
contraction model: it checks your environment, asks what you need the tension for (tissue, calcium
source, length, scale), proposes a model and a coupling scheme, and builds and checks the
simulation.

- **Claude Code:** `/plugin marketplace add ComputationalPhysiology/crossbridge` then
  `/plugin install crossbridge@crossbridge`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add ComputationalPhysiology/crossbridge --skill crossbridge-models`
- **Manually:** copy [`plugins/crossbridge/skills/crossbridge-models`](https://github.com/ComputationalPhysiology/crossbridge/tree/main/plugins/crossbridge/skills/crossbridge-models)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

See the section "Using crossbridge with an AI agent" below.

## Documentation
Documentation is available at [https://computationalphysiology.github.io/crossbridge](https://computationalphysiology.github.io/crossbridge). It includes a user guide, API reference, and model background/references.

## Basic Usage
To most basic usage its to solve for a single cell. The `RDQ18` class provides an `advance_ODE` method that takes in the time step, calcium concentration, and sarcomere length to update the internal state of the model. This can then be used to compute an active tension based on the fraction of permissive crossbridges.

```python
import numpy as np
from crossbridge import RDQ18, calcium_trace, sl_trace

# Initialize a model with 1 cell
num_cells = 1
dt = 0.01
dt_sarc = 2.5e-5
sarcomere = RDQ18(num_cells=num_cells, Ta_max=60.0, params={"dt": dt_sarc})

# Inputs
t = np.arange(0, 1, dt)  # Time array [s]
Ca = calcium_trace(t)
SL = sl_trace(t)

Ta = np.zeros((len(t), num_cells))  # Active tension array [kPa]
# Advance the ODEs by one time step
for i, (Cai, SLi) in enumerate(zip(Ca, SL)):
    sarcomere.advance_ODE(dt, Cai, SLi)  # Advance the model by one time step)
    Ta[i, :] = sarcomere.get_active_tension()  # Get the active tension for each cell

import matplotlib.pyplot as plt

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
ax[0].plot(t, Ca)
ax[0].set_ylabel("Calcium [uM]")
ax[1].plot(t, SL)
ax[1].set_ylabel("Sarcomere Length [um]")
ax[2].plot(t, Ta)
ax[2].set_ylabel("Active Tension [kPa]")
ax[2].set_xlabel("Time [s]")
fig.tight_layout()
plt.show()
```
![Example Output](https://github.com/user-attachments/assets/4d07bea6-9f5d-4aae-a1df-2debe6199999)


## Coupling to Electrophysiology and Mechanics
Most cellular and tissue-level simulations will require coupling the `RDQ18` model to electrophysiology and mechanics. The `advance_ODE` method is designed to be called at every time step of a larger simulation loop, allowing the sarcomere dynamics to evolve in response to changing calcium and length conditions.

The calcium concentration can be either a scalar (if all cells/integration points are assumed to have the same calcium transient) or an array with one entry per cell/integration point. The sarcomere length can similarly be a scalar or an array. Below is a pseudo-code example of how this coupling might look in a larger simulation loop:

```python
...

SL = np.full(num_cells, 2.2)  # Initial sarcomere length [um]
for t in time_steps:
    # Compute calcium from electrophysiology model
    Cai = compute_calcium(t)
    sarcomere.advance_ODE(dt, Cai, SL)
    # Compute active tension and update mechanics
    active_tension = sarcomere.get_active_tension()
    # Update mechanics model with new active tension
    # and compute new sarcomere length (SL) based on
    # the mechanical response of the tissue
    SL = compute_new_length(active_tension, SL)
...
```

## Examples & Demos

The `demo/` folder contains several scripts demonstrating how to couple the `crossbridge` model to different physics scales. See [demos](demo/index.md) for a description of each demo and how to run them.


## Testing and Development
We use `pytest` for unit testing. To run the test suite and check code coverage:
```bash
pytest
```
To run the pre-commit linters (Ruff and MyPy):
```bash
pre-commit run --all-files
```

## Using crossbridge with an AI agent

The `crossbridge-models` skill (installed as above) turns a coding agent into a guide for
contraction models. It

- checks that crossbridge is installed (by its models, not its version string), and what else the
  plan needs (numba, gotranx and a cell model, zero-mech, dolfinx with fenicsx-pulse or
  simcardemsx);
- asks you, one question at a time, about your goal, the tissue, where the calcium and the
  sarcomere length come from, and how many cells;
- proposes alternatives with measured trade-offs (which of the nine models, at what cost; which
  parameter set; segregated coupling with the active stiffness or a monolithic one; one- or
  two-way calcium coupling; the class or code generated from its `.ode` file) and recommends one;
- writes the simulation as a script, checks the tension, its convergence in `dt` and its physics,
  and hands over the numbers with the units at every boundary;
- knows the common pitfalls (calcium in mM, skinned-cell default parameters, `Ta_max` ignored by
  most models, misspelled parameters ignored, segregated coupling without `Ka`, troponin buffered
  twice);
- never installs anything without asking.

Describe what you want, for example

> Run an isometric twitch with the Land model driven by a ToR-ORd calcium transient

and the agent loads the skill on its own; or invoke it explicitly (`/crossbridge:crossbridge-models`
in Claude Code, `/crossbridge-models` if you copied the folder). Update it with
`/plugin marketplace update crossbridge` or `npx skills update`.

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
