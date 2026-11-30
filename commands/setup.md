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
4. While it builds, ask whether scagent should update itself automatically. Explain that updates can
   change tool behavior between sessions of one analysis (recommend yes while the plugin is in
   development, no for analyses that must be reproduced). If yes, add this to the
   `extraKnownMarketplaces` object in `~/.claude/settings.json`, keeping existing entries and using
   the repo the user installed the marketplace from:

   ```json
   "scagent": {
     "source": { "source": "github", "repo": "<owner>/scagent-sdk" },
     "autoUpdate": true
   }
   ```

5. When the build finishes, report whether each environment check passed and tell the user to
   restart the session so the scagent tools pick up the environments.
