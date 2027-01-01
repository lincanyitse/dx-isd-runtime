# dx-isd Makefile — 训练、推理、测试、打包与部署
# 使用方式：make <target>（Windows 下可用 mingw32-make / make）

SHELL := bash

# ---- 可覆盖参数 ----
PYTHON         ?= python3.12
VENV           ?= training/.venv
ifeq ($(OS),Windows_NT)
PY_SUBDIR      := Scripts
PY_EXT         := .exe
else
PY_SUBDIR      := bin
PY_EXT         :=
endif
PY_ABS         = $(abspath $(VENV))
VENV_PY        = $(PY_ABS)/$(PY_SUBDIR)/python$(PY_EXT)
ifeq ($(wildcard $(VENV)/$(PY_SUBDIR)/python$(PY_EXT)),)
PY             ?= $(PYTHON)
else
PY             ?= $(VENV_PY)
endif
PYO3_PYTHON    ?= $(VENV_PY)
PIP_INDEX      ?= https://pypi.org/simple
TORCH_INDEX    ?= https://download.pytorch.org/whl/cpu

# 训练参数
EPOCHS         ?= 3
MODEL_VERSION  ?= dev

# Rust / 打包
CARGO          ?= cargo
ORT_VERSION    ?= 1.32.0
ARCH           ?= $(shell uname -m)
PKG_NAME       ?= dx-isd-$(MODEL_VERSION)-linux-$(ARCH)
DIST_DIR       ?= dist
STAGE_DIR      := $(DIST_DIR)/$(PKG_NAME)

# 部署参数（make deploy HOST=203.0.113.10 USER=root DEST=/opt/dx-isd SERVICE_PORT=8091）
HOST           ?=
USER           ?= root
SSH_PORT       ?= 22
DEST           ?= /opt/dx-isd
SERVICE_PORT   ?= 8091

.PHONY: help setup lint test check contract-check sample-data train package deploy clean clean-dist

help: ## 显示所有目标
	@echo "dx-isd targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

setup: ## 创建 Python venv 并安装依赖（CPU torch）
	$(PYTHON) -m venv $(VENV)
	$(VENV_PY) -m pip install --upgrade pip -i $(PIP_INDEX)
	$(VENV_PY) -m pip install torch --index-url $(TORCH_INDEX)
	$(VENV_PY) -m pip install -r training/requirements.txt -r training/requirements-dev.txt -i $(PIP_INDEX)
	$(PYTHON) tools/fetch_ort.py

lint: ## Python ruff + Rust clippy / fmt
	$(PY) -m ruff check training/src training/scripts training/tests deploy/verify_contract.py tools
	$(PY) -m ruff format --check training/src training/scripts training/tests deploy/verify_contract.py tools
	cd inference && $(CARGO) fmt --check && $(CARGO) clippy --all-targets -- -D warnings

test: ## 运行 Python 与 Rust 测试
	$(PY) -m pytest training/tests -q
	cd inference && PYO3_PYTHON="$(PYO3_PYTHON)" $(CARGO) test

contract-check: ## 校验两份 OpenAPI 契约与测试向量
	$(PY) deploy/verify_contract.py contracts

check: lint test contract-check ## 全部质量门禁

sample-data: ## 生成示例数据的分层切分
	cd training && "$(PY)" scripts/make_sample_data.py

train: sample-data ## 跑一次训练并导出 ONNX（EPOCHS=... MODEL_VERSION=...）
	cd training && HF_HOME=$${HF_HOME:-$$(pwd)/.cache/hf} "$(VENV_PY)" scripts/train.py \
		--config configs/baseline.yaml --set train.epochs=$(EPOCHS) \
		--version $(MODEL_VERSION) --export-dir exports

ORT_SO         ?=
$(DIST_DIR)/.ort-$(ORT_VERSION):
	mkdir -p "$(DIST_DIR)/.ort-$(ORT_VERSION)" "$(DIST_DIR)/ort-unpack"
	if [ -n "$(ORT_SO)" ] && [ -f "$(ORT_SO)" ]; then \
		cp "$(ORT_SO)" "$(DIST_DIR)/.ort-$(ORT_VERSION)/libonnxruntime.so"; \
	elif [ -f inference/lib/libonnxruntime.so ] && [ "$$(uname -s)" = "Linux" ]; then \
		cp inference/lib/libonnxruntime.so "$(DIST_DIR)/.ort-$(ORT_VERSION)/libonnxruntime.so"; \
	else \
		$(PYTHON) tools/fetch_ort.py --version $(ORT_VERSION) --platform linux-x64 --out "$(DIST_DIR)/.ort-$(ORT_VERSION)"; \
	fi
	touch "$@"

ORT_SO_CACHE    = $(DIST_DIR)/.ort-$(ORT_VERSION)

package: $(ORT_SO_CACHE) ## 打 Linux 部署 tar.gz 包（二进制 + libonnxruntime.so + 训练代码 + 部署脚本；不含业务模型）
	cd inference && $(CARGO) build --release
	rm -rf "$(STAGE_DIR)"
	mkdir -p "$(STAGE_DIR)/bin/lib" "$(STAGE_DIR)/src" "$(STAGE_DIR)/deploy" "$(STAGE_DIR)/contracts"
	cp inference/target/release/intent-inference "$(STAGE_DIR)/bin/"
	cp "$(ORT_SO_CACHE)/libonnxruntime.so" "$(STAGE_DIR)/bin/lib/"
	cp -r training/src/intent_training "$(STAGE_DIR)/src/"
	cp training/requirements.txt "$(STAGE_DIR)/"
	cp contracts/single-program.openapi.yaml contracts/datamanage.openapi.yaml "$(STAGE_DIR)/contracts/"
	cp deploy/dx-isd.service deploy/deploy.sh deploy/healthcheck.sh deploy/verify_contract.py "$(STAGE_DIR)/deploy/"
	chmod +x "$(STAGE_DIR)/deploy/"*.sh
	tar -czf "$(DIST_DIR)/$(PKG_NAME).tar.gz" -C "$(DIST_DIR)" "$(PKG_NAME)"
	sha256sum "$(DIST_DIR)/$(PKG_NAME).tar.gz" | tee "$(DIST_DIR)/$(PKG_NAME).tar.gz.sha256"
	@echo "package ready: $(DIST_DIR)/$(PKG_NAME).tar.gz"

deploy: package ## 打包并远程部署到指定主机（必须显式指定 HOST=...）
	@test -n "$(HOST)" || { echo "usage: make deploy HOST=<host> USER=<user> DEST=/opt/dx-isd SERVICE_PORT=8091"; exit 2; }
	scp -P $(SSH_PORT) "$(DIST_DIR)/$(PKG_NAME).tar.gz" "$(USER)@$(HOST):/tmp/$(PKG_NAME).tar.gz"
	ssh -p $(SSH_PORT) "$(USER)@$(HOST)" "set -e; mkdir -p '$(DEST)/releases' && tar -xzf '/tmp/$(PKG_NAME).tar.gz' -C '$(DEST)/releases' && bash '$(DEST)/releases/$(PKG_NAME)/deploy/deploy.sh' '$(DEST)' '$(SERVICE_PORT)' && rm -rf '$(DEST)/releases/$(PKG_NAME)' '/tmp/$(PKG_NAME).tar.gz'"

clean-dist: ## 清理打包产物
	rm -rf $(DIST_DIR)

clean: clean-dist ## 清理训练实验、缓存与构建产物
	rm -rf training/experiments training/data/processed training/data/versions training/.pytest_cache training/.ruff_cache
	rm -rf inference/target
