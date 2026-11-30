# scagent-sdk

A skill-driven single-cell RNA-seq analysis agent.

## OpenCode

### Setup

```bash
git clone git@github.com:hussenmi/scagent-sdk.git
cd scagent-sdk
source setup_gpu.sh
```

The first run builds the compute environments in `$PIXI_SCAGENT/workspace` and may take a while.

### Run

The interactive interface is [scagent-oc-spike](https://github.com/hussenmi/scagent-oc-spike); follow its setup, then from your analysis directory:

```bash
scagent
```

Optional: put `TAVILY_API_KEY` in `.env` (see `.env.example`) to enable web research.

## Claude Code

Install scagent as a Claude Code plugin, no clone needed. Run these inside Claude Code:

```
/plugin marketplace add hussenmi/scagent-sdk
/plugin install scagent@scagent
/scagent:setup
```

`/scagent:setup` builds the compute environments (it asks where, default `~/.scagent`) and asks
whether scagent should update itself automatically. Restart the session when it finishes. Run
Claude Code on a GPU node for the GPU tools.
