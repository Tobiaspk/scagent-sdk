---
description: Build scagent's compute environments on this machine
---

Set up scagent's compute environments with `scagent setup`.

1. Explain that setup builds the scientific environments this machine needs (RAPIDS where CUDA is
   available, a CPU stack otherwise), takes several GB, and can take a while the first time. Ask
   where to put them: the default is `~/.scagent/envs`; on clusters with small home quotas suggest
   a project or software volume. On MSKCC's Iris, also pass `--site iris`.
2. Show the plan first, then build, running the second command in the background:

   ```bash
   uvx --from git+https://github.com/hussenmi/scagent-sdk scagent setup --dry-run [--envs-dir DIR]
   uvx --from git+https://github.com/hussenmi/scagent-sdk scagent setup [--envs-dir DIR]
   ```

   Setup needs [Pixi](https://pixi.sh); if it reports Pixi missing, show the user the install
   command it prints rather than running it yourself.
3. When it finishes, report its check for each capability, and tell the user to restart Claude
   Code (or run `/mcp` and reconnect scagent) so the tools see the new environments.
