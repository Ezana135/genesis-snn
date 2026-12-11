# Genesis SNN — sparse-spike developmental mind

**Public research code** for the original Genesis candidate: a local **spiking neural network (SNN-style)** developmental individual with a fixed sheet of units, STDP-like adaptation, turnover, talk, and a live 3D firing map.

Sibling project (different architecture): [`genesis-cognon`](https://github.com/Ezana135/genesis-cognon) — typed Cognon units + teach/ask relations (not spikes).

---

## What this is

Genesis SNN is an attempt to grow a **single persistent mind** as a sparse spike fabric:

| Piece | Role |
|--------|------|
| **Units (cells)** | Up to **6144** spike cells with job bands (sense / act / …) — not anatomical “brain lobes” |
| **Connections** | Synaptic weights that adapt with experience |
| **Turnover** | Near the ceiling, weak mature cells are replaced/rewired (`turnover -N/+N`) instead of growing forever |
| **Talk + map UI** | Side-by-side chat and Three.js **firing map** on `http://127.0.0.1:8765/` |
| **Experience** | Text teaching, scenes, optional open-world video sight, research hooks |

It is **not** an LLM. Speech is templates + stored encounters from the core. It does **not** claim consciousness, ChatGPT parity, or a passed “Success Contract.”

### Candidate C posture (locked product target)

- Cap: **6144 units**
- Get better by denser useful structure and turnover **inside** the cap — not by raising unit count
- Competence = encounters, relations, recall, native speak-from-core — not a bolted-on LLM mouth

---

## How it differs from Cognon

| | **genesis-snn** (this repo) | **genesis-cognon** |
|--|-----------------------------|--------------------|
| Unit of mind | Spike cell / synapse sheet | Typed executable **Cognon** |
| Learning | STDP-like, turnover, experience log | Teach relations → mint Cognons; reason by firing Cognons |
| Default UI port | `:8765` | `:8768` (or `:8766` in older lab notes) |
| Persistence | `data/state.npz` | SQLite Cognon / concept store |
| Best at | Living firing map, developmental sheet | Explicit “what is X?”, transitive relations, source reading |

Both are **local research candidates** for Project Genesis. Neither replaces the other until a founder cutover says so.

---

## Quick start

Requires **Python 3.11+** (3.12 recommended) and NumPy.

```bash
git clone https://github.com/Ezana135/genesis-snn.git
cd genesis-snn
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install .

mkdir -p data
python -u genesis.py --state data/state.npz --port 8765
```

Open **http://127.0.0.1:8765/** (Safari needs the full URL **with port**).

Chat POSTs go to `/message` with header `X-Genesis-Token` (token is injected into the served page at boot). Status: `/state`, map: `/graph`, resources: `/resources`.

Fresh clones start an empty mind — no personal brain state ships in this repo.

### Keep-alive (optional)

`scripts/keep_alive.sh` relaunches this repo’s UI on `:8765`. Do **not** enable a LaunchAgent from this README without an explicit operator decision — the script is provided; scheduling it is yours.

---

## Layout

```
genesis.py          # entry
src/genesis/        # being, runtime, communication, mechanism, world_sight, …
public/index.html   # Talk + 3D firing map
public/scenes/      # small local teaching scenes
scripts/            # teachers, batteries, helpers
docs/               # contracts / notes
data/               # local-only brain state (gitignored)
```

---

## Honesty / non-claims

- **Subjective experience:** unestablished  
- **Success Contract / Gate 1:** not passed by shipping this code  
- **General intelligence:** unestablished  
- Live personal `state.npz` from a founder machine is **not** in this repo  

---

## What is *not* in this repo

- No live personal mind state (`state.npz` / SQLite brains)
- No API keys, tokens, or `.env` files
- No local absolute paths from a private lab machine
- Copyright name is the public author only

Anyone cloning gets a fresh local mind on first run.

## License

MIT — see [LICENSE](LICENSE).
