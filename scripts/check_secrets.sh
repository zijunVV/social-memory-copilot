#!/usr/bin/env bash
# 硬编码密钥自查。有任何命中就以非 0 退出。
set -uo pipefail
cd "$(dirname "$0")/.."
FAIL=0

echo "🔍 扫描硬编码密钥…"

# 真实 key 的常见前缀。
# 唯一豁免：tests/unit/test_observability.py 里有**故意构造的假 key**，
# 用来验证日志脱敏能把它们打掉。豁免一个文件比放宽正则安全。
if grep -rInE '(sk-[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|xoxb-[0-9]{8,})' \
    --include='*.py' --include='*.md' --include='*.html' --include='*.yml' --include='*.toml' \
    --exclude-dir=.venv --exclude-dir=.git . \
    | grep -v '^./tests/unit/test_observability.py:' ; then
  echo "❌ 发现疑似真实 API Key"; FAIL=1
fi

# 代码里给 key 赋非空字面量
if grep -rInE '(api_key|API_KEY|password|secret|token)\s*[:=]\s*["'"'"'][A-Za-z0-9_-]{12,}["'"'"']' \
    --include='*.py' --exclude-dir=.venv --exclude-dir=.git app/ tests/ scripts/ ; then
  echo "❌ 代码里出现疑似密钥字面量"; FAIL=1
fi

# .env 不该被提交
if [ -f .gitignore ] && grep -q '^\.env$' .gitignore; then
  echo "✅ .env 已在 .gitignore 中"
else
  echo "❌ .env 没有被 .gitignore 忽略"; FAIL=1
fi

# .env.example 里不该有真值
if grep -qE '^(GOOGLE_API_KEY|OPENAI_API_KEY)=.+' .env.example 2>/dev/null; then
  echo "❌ .env.example 里填了真实 key"; FAIL=1
fi

[ $FAIL -eq 0 ] && echo "✅ 未发现硬编码密钥" && exit 0
exit 1
