# 仓库协作约定

## Commit message

所有新提交遵循 Conventional Commits，统一使用 `type(scope): description`。

- `type` 和 `scope` 使用小写英文；描述使用简短英文，直接说明改动。
- 修复用 `fix`，新增功能用 `feat`，重构用 `refactor`，性能优化用 `perf`，文档用 `docs`，测试用 `test`，维护用 `chore`。
- `scope` 对应改动模块，例如 `training`、`data`、`predictor`、`repo`；同一模块沿用相同名称。
- 不兼容变更使用 `type(scope)!: description`，并在正文写明 `BREAKING CHANGE: ...`。

示例：`fix(training): save last checkpoint independently of best metrics`。
