# 🌌 Gravity-Sim — Python N-Body Gravity Simulator

**Gravity-Sim** is an internship-ready Python project that simulates gravitational interactions between many bodies.  
It combines computational physics, algorithmic optimization, and real-time visualization into one system.  

The project demonstrates skills in numerical methods, data visualization, software engineering best practices, and performance optimization — making it a strong showcase for both academic and industry opportunities.

---

## ✨ Features
- ⚖️ Accurate **N-body physics** with adjustable parameters
- 🌳 **Barnes–Hut quadtree solver** (O(N log N)) for scalability
- 🔄 **Verlet & Leapfrog integrators** for stable time evolution
- 🎨 Real-time **interactive Pygame visualization**
- 🌈 Multiple **themes** (Aurora, Solar, Mono) with trails & glow
- ⏺ **Hotkeys** for control: pause, reset, time warp, screenshots, recording
- 🧪 Verified with **pytest unit tests** and type checking (`mypy`)
- 📊 **Headless mode** for CSV output, offline analysis, and video rendering

---

## 📖 Design Overview

### 1. Physics Engine
- **State representation**: positions, velocities, masses
- **Integrators**:  
  - *Velocity Verlet* → stable, energy-conserving  
  - *Leapfrog* → simple and efficient for orbital mechanics
- **Solvers**:  
  - *Direct N²* force calculation (high accuracy, small systems)  
  - *Barnes–Hut* quadtree (fast, large systems)

### 2. Simulation
- Configurable via YAML (bodies, steps, timestep, solver, integrator)
- Outputs **CSV logs** and optionally **frame images**
- Metrics: total energy, momentum for physical validation

### 3. Interactive Visualization
- Built with **Pygame**, supports:  
  - Zoom / auto-fit camera  
  - Trails behind bodies  
  - Multiple color palettes  
  - HUD overlay (FPS, timestep, solver info)

### 4. CLI (Command Line Interface)
- `run` → interactive mode  
- `simulate` → headless batch simulation  
- `render` → compile frames into GIF/MP4  
- `benchmark` → performance test across body counts

---

## 🗂 Project Structure
gravity-sim/
├─ src/gravity_sim/ # Core source code
│ ├─ config.py # YAML config loader
│ ├─ bodies.py # State representation
│ ├─ integrators.py # Verlet, Leapfrog
│ ├─ barns_hut.py # Barnes–Hut solver
│ ├─ direct.py # Direct solver
│ ├─ simulate.py # Headless simulation
│ ├─ interactive.py # Pygame visualizer
│ ├─ io.py # CSV & frame saving
│ ├─ metrics.py # Energy & momentum
│ └─ cli.py # Command-line interface
│
├─ examples/ # YAML configs
│ ├─ two_body.yaml
│ ├─ three_body.yaml
│ ├─ plummer.yaml
│ └─ disk_galaxy.yaml
│
├─ tests/ # pytest unit tests
├─ media/ # screenshots, videos (generated)
├─ runs/ # simulation outputs (generated)
├─ pyproject.toml # dependencies & dev tools
└─ README.md # documentation

##Project Highlights.
    Built a modular physics engine with interchangeable solvers/integrators

    Optimized with Barnes–Hut algorithm for large-scale performance

    Applied numerical methods and stability checks (energy conservation)

    Designed a clean, extensible Python package with CLI + configs

    Implemented testing, linting, type checks for software engineering rigor

    Added interactive visualization & controls for intuitive demos

##License 
MIT License – free to use, modify, and distribute.
