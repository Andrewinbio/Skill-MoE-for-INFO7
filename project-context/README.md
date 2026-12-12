# Project context and active protocol

**Start with [protocol-step01.md](protocol-step01.md).** It reconciles the
current proposal with the professor's feedback and rubric. The professor's
feedback takes precedence over conflicting proposal language, including the
earlier amendment dropping router-confidence comparisons.

The routed primary collection and held-out replay are complete. See the
[results and reproduction commands](../analysis/README.md#reproduce-the-completed-primary-run)
and [Cheaha implementation notes](../experiments/README.md#routed-collection-on-cheaha).

`primary-protocol-final.md` and `analysis/primary-study.json` (at the repository
root) describe the **superseded same-model-only plan**. Its validator checks
historical artifact consistency, not approval or readiness for the restored
router study. Do not use those files to launch the primary experiment.

The Qwen3-only smoke results and existing analysis code are development evidence.
Their router-confidence fields are null and do not implement the required router
comparison.

These Markdown files were copied from the parent workspace's `project-context/`
directory for publication. Historical paths containing `Skill-MoE-for-INFO7/`
refer to this repository root. The copies retain the original context and
historical result records.
