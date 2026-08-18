# Google ADK 2.7.1 API 核对记录

> 生成方式：对**已安装的** `google-adk==2.7.1` 做 introspection（`inspect.signature` / `model_fields`），
> 而不是凭记忆。复现命令见文末。

## 版本

- PyPI `google-adk` 最新稳定版：**2.7.1**，`requires_python >=3.10`
- 本项目实际安装：`google.adk.__version__ == "2.7.1"`，Python 3.13.15

## 关键签名（实测输出）

```
Runner.__init__(self, *, app=None, app_name=None, agent=None, node=None,
                plugins=None, artifact_service=None, session_service: BaseSessionService,
                memory_service=None, credential_service=None,
                plugin_close_timeout=5.0, auto_create_session=False)

Runner.run_async(self, *, user_id, session_id, invocation_id=None,
                 new_message: types.Content|None = None, state_delta=None,
                 run_config=None, yield_user_message=False) -> AsyncGenerator[Event, None]

BaseSessionService.create_session(self, *, app_name, user_id, state=None, session_id=None) -> Session
BaseSessionService.get_session(self, *, app_name, user_id, session_id, config=None) -> Session|None
DatabaseSessionService.__init__(self, db_url: str|None = None, db_engine: AsyncEngine|None = None, **kwargs)

BaseLlm.generate_content_async(self, llm_request: LlmRequest, stream: bool=False)
    -> AsyncGenerator[LlmResponse, None]
LiteLlm.__init__(self, model: str, **kwargs)
Gemini.supported_models() == ['gemini-.*', 'gemma-4.*', 'model-optimizer-.*', ...]

ToolContext.request_confirmation(self, *, hint: str|None = None, payload: Any|None = None) -> None
```

## `LlmAgent` 字段（节选，2.7.1）

`name, description, model, instruction, global_instruction, static_instruction, tools,
input_schema, output_schema, state_schema, sub_agents, output_key, planner, code_executor,
include_contents, mode('chat'|'task'|'single_turn'), disallow_transfer_to_parent/peers,
before_agent_callback, after_agent_callback, before_model_callback, after_model_callback,
on_model_error_callback, before_tool_callback, after_tool_callback, on_tool_error_callback,
retry_config, timeout, rerun_on_resume, wait_for_output`

## 与 1.x 相比，本项目踩到的**版本差异**

1. **回调第一参数是 `google.adk.agents.Context`**，不再是 1.x 的 `CallbackContext`。
   写 `before_model_callback(callback_context, llm_request)` 也能跑（位置参数），但类型标注要用 `Context`。
2. `Runner` 全部是**关键字参数**，且新增 `app` / `node` / `plugins`；`session_service` 必填。
3. `ToolContext` 新增 `request_confirmation` / `tool_confirmation` / `resume_inputs` 等 HITL 原语，
   以及 `render_ui_widget`、`search_memory`、`add_memory`。
4. `google-adk` 默认不带 SQLAlchemy；`DatabaseSessionService` 需要 `pip install "google-adk[db]"`。
5. 函数工具的 JSON-Schema 声明会打印 `[EXPERIMENTAL] FeatureName.JSON_SCHEMA_FOR_FUNC_DECL` 警告，属正常。

## 为什么 HITL 走应用层 `pending_actions` 而不是 ADK `request_confirmation`

ADK 原生 `ToolContext.request_confirmation()` 把确认请求塞进 `event_actions.requested_tool_confirmations`，
要求客户端按 ADK 的 function-response 协议回灌确认结果才能续跑。它很适合 `adk web` 那种宿主。

本项目需要：**跨会话**恢复未决动作、REST 端点单独确认（`POST /actions/{id}/confirm`）、
以及可离线单测的 `proposed→confirmed→executed|failed` 状态机与合规率评测。
因此确认状态落库为一等公民 `pending_actions`，工具在未确认时**只写 proposed 并直接返回**，
执行副作用的代码路径与工具调用路径物理分离（`services/action_executor.py`），
这样"未确认动作不会执行"是结构性保证，不依赖模型是否听话。

两者不冲突：`agents/callbacks.py` 里同时把 pending action 通过 `tool_context.actions` 暴露，
未来接 `adk web` 可以再挂上原生确认。

## 复现

```bash
.venv/bin/python -c "
import inspect
from google.adk.runners import Runner
from google.adk.agents import LlmAgent
print(inspect.signature(Runner.__init__))
print(inspect.signature(Runner.run_async))
print(list(LlmAgent.model_fields))
"
```
