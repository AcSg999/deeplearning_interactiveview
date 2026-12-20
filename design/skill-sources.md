# NNlab design skills

These are project-local authoring and review guides, not HTML dependencies.
No upstream installer, package script, hook, downloaded executable, or browser
extension is needed. Use the Markdown and review rendered NNlab locally.

| Skill | Scope | Pinned source and license |
| --- | --- | --- |
| `frontend-design` | Choose an intentional layout, type hierarchy and visual direction; avoid generic AI components. | [Anthropic frontend-design](https://github.com/anthropics/skills/tree/c82f95bc9d46711013adb11f692bcd915f559ce0/skills/frontend-design), Apache-2.0. |
| `design-review` | Review rendered screens with a specific observable issue, a before/after fix and why it helps; prioritize hierarchy, interaction and accessibility. | [Humbleteam design-review](https://github.com/humbleteam/design-review/tree/94be2263267f18852670afc09eba34c5ccf98307), MIT. |

Read the direction guide before changing a surface; use the review rubric after
rendering it at desktop and phone sizes. Then verify keyboard navigation,
reduced motion, and actual task completion in the offline HTML. NNlab's visual
identity, independent hand-written exercise, and one-screen RNN playback take
precedence over decorative suggestions. Only invoke local tools already approved
for the task; do not transfer code, drafts or screenshots to external services.

## Visual composition & motion

Three MIT-licensed project-local [MengTo Skills](https://github.com/MengTo/Skills/tree/f66477f9e173bfb3b14af52dcbdb685298b86afb/agent-skills/web-design), pinned to `f66477f9e173bfb3b14af52dcbdb685298b86afb`:

- `editorial-tech`: purposeful type hierarchy, fine rules, selectively applied accent.
- `split-layout-technical`: separate the working surface from supporting context and keep each legible at responsive sizes.
- `animation-systems`: purposeful movement, restrained feedback and reduced motion.

Only the guides and their MIT license are imported. No demos, fonts, visual
assets or third-party code are bundled or executed.
