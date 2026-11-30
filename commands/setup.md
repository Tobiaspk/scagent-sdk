---
description: Build the scagent compute environments (RAPIDS, CellBender, diffxpy)
---

Build the scagent compute environments.

1. Ask the user where to store them. The default is `~/.scagent`; if `~/.scagent/.env` already sets
   `PIXI_SCAGENT`, offer that path. The environments take several GB, and some clusters cap home
   directories (Iris: 100 GB), so suggest a project or software volume there.
2. If the user picked a non-default path, add `PIXI_SCAGENT=<path>` to `~/.scagent/.env` (create the
   file if needed) so later sessions find the environments.
3. Run this with Bash in the background, since the first build can take a long time:

   ```bash
   PIXI_SCAGENT=<path> bash -c 'source "${CLAUDE_PLUGIN_ROOT}/setup_gpu.sh"'
   ```

   It needs `uv` and `pixi` on PATH or in their usual install locations.
4. When it finishes, report whether each environment check passed and tell the user to restart the
   session so the scagent tools pick up the environments.
