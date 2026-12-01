# Round 25-C1 main integration record and future review path

## Integration performed

1. Verified local and remote main `49140e091ea8d7925ad79663067843584e35fca0`, research `54975853663c67f0b0a279b1e7df05afa6b41247`, clean research worktree, and absent candidate ref.
2. Compared changes from common ancestor `15a35b9944cc11ed698324566dcc13b9481a8dac`; the main-only historical archive and research engineering paths did not overlap. The one shared `PROJECT_STATE.md` was changed on research only.
3. Created `release/formal-training-v1` at main and merged research with `git merge --no-ff --no-edit`. Git produced merge commit `0a52769845e29ec9f98e8200b21739dedfe7c65a`, with zero merge conflicts.
4. Checked every Git blob in the merge tree. Main-only files and research files were preserved. The shared `PROJECT_STATE.md` uses the research blob; both parent blobs remain in Git history. See `ROUND25C_RELEASE_INVENTORY.md` and `ROUND25C_SHA_MANIFEST.json`.
5. Applied candidate-only output path and authorization adjustments after that merge. The frozen data protocol, registries and training proposal were not modified.

## Future main review

Submit `release/formal-training-v1` as a PR into main only after independent review of its merge commit, candidate changes, protected SHA manifest, regression evidence and authorization gate. Review the superseded `PROJECT_STATE.md` explicitly; if main's historical state note needs to appear in the current document, add an additive follow-up instead of discarding either parent history. Do not infer formal training approval from PR creation, branch name, merge or future tag. A future freeze should bind a separate approval record to the final full commit and config/source/data identities after the commit exists. A tracked file cannot contain its own commit SHA.

This round does not merge main, create a final tag, start training, or create an approval record.
