# 将 deploy_mujoco 项目上传到 GitHub 的完整计划

## 项目概览

当前项目 [`deploy_mujoco`](.) 是一个 MuJoCo 机器人仿真项目，包含：
- Python 脚本：`play_onnx.py`、`utils.py`
- 配置文件：`configs/titatit_onnx.yaml`
- ONNX 模型文件：`onnx/titatit_arm.onnx`
- 机器人描述文件：`titatit_description/`（含 DAE、STL、URDF、XML 等）
- 依赖文件：`requirements.txt`
- 文档：`README.md`

## 前提条件

在执行以下步骤前，请确认：
1. ✅ 你已拥有 [GitHub](https://github.com) 账号
2. ✅ 本地已安装 Git（可通过 `git --version` 检查）
3. ✅ 知道你想使用的 GitHub 仓库名称

---

## 详细步骤

### 步骤 1: 初始化本地 Git 仓库

```bash
cd /home/aiseon/tita/deploy_mujoco
git init
```

这会在项目根目录创建一个 `.git` 目录，将当前目录变为 Git 仓库。

### 步骤 2: 创建 `.gitignore` 文件

需要排除以下类型的文件，避免将不必要的文件上传到 GitHub：

| 排除项 | 原因 |
|--------|------|
| `__pycache__/` | Python 字节码缓存 |
| `*.pyc` | Python 编译文件 |
| `.DS_Store` | macOS 系统文件 |
| `*.egg-info/` | Python 包信息 |
| `venv/`、`.venv/` | Python 虚拟环境 |
| `.vscode/` | VS Code 配置（可选） |

建议的 `.gitignore` 内容：

```
__pycache__/
*.pyc
.DS_Store
*.egg-info/
venv/
.venv/
```

> **注意**：`onnx/titatit_arm.onnx` 是模型二进制文件，大小可能较大。如果 GitHub 提示文件过大（超过 100MB），需要使用 [Git LFS](https://git-lfs.com) 来管理。如果文件较小则无需担心。

### 步骤 3: 添加文件并提交

```bash
git add .
git commit -m "feat: initial commit - MuJoCo ONNX deployment project"
```

这会添加所有未被 `.gitignore` 排除的文件，并创建第一个提交。

### 步骤 4: 在 GitHub 上创建远程仓库

有两种方式：

#### 方式 A: 通过 GitHub 网页创建
1. 登录 [GitHub](https://github.com)
2. 点击右上角 `+` → `New repository`
3. 填写仓库名称（例如 `deploy_mujoco`）
4. 选择 **Public**（公开）或 **Private**（私有）
5. **不要勾选** "Initialize this repository with a README"（因为我们已有 README）
6. 点击 `Create repository`

#### 方式 B: 通过 GitHub CLI 创建（如已安装 gh）
```bash
gh repo create deploy_mujoco --public --source=. --remote=origin --push
```

### 步骤 5: 关联本地仓库并推送

创建好远程仓库后，执行：

```bash
# 添加远程仓库（替换 YOUR_USERNAME 为你的 GitHub 用户名）
git remote add origin https://github.com/YOUR_USERNAME/deploy_mujoco.git

# 推送到 GitHub
git branch -M main
git push -u origin main
```

### 步骤 6: 验证上传结果

```bash
# 查看远程仓库信息
git remote -v

# 查看提交历史
git log --oneline
```

然后打开浏览器访问 `https://github.com/YOUR_USERNAME/deploy_mujoco` 确认文件已成功上传。

---

## 常见问题与解决方案

### Q1: 推送时提示 "Repository not found"
- 确认远程仓库 URL 中的用户名和仓库名正确
- 确认已在 GitHub 上创建了仓库

### Q2: 推送时提示认证失败
- 从 2021 年 8 月起，GitHub 不再支持密码认证
- 推荐使用 **Personal Access Token (PAT)**：
  1. GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
  2. 生成新 token，勾选 `repo` 权限
  3. 推送时用 token 代替密码

### Q3: 文件过大（超过 GitHub 100MB 限制）
- 安装 Git LFS：`sudo apt install git-lfs` 或 `brew install git-lfs`
- 跟踪大文件：`git lfs track "onnx/*.onnx"`
- 提交 `.gitattributes`：`git add .gitattributes && git commit -m "add git lfs"`

### Q4: 想修改已推送的提交信息
```bash
git commit --amend -m "新的提交信息"
git push --force-with-lease
```

---

## 流程图

```mermaid
flowchart TD
    A[开始] --> B[git init 初始化仓库]
    B --> C[创建 .gitignore]
    C --> D[git add . 暂存文件]
    D --> E[git commit 提交]
    E --> F{已在 GitHub 创建仓库?}
    F -->|否| G[登录 GitHub 创建新仓库]
    G --> H[git remote add origin]
    F -->|是| H
    H --> I[git push 推送到 GitHub]
    I --> J[验证上传结果]
    J --> K[完成]
```

---

## 需要你确认的信息

在开始执行前，请确认以下信息：

1. **GitHub 用户名**是什么？
2. **仓库名称**想叫什么？（例如 `deploy_mujoco` 或其它名称）
3. 仓库设为 **Public**（公开）还是 **Private**（私有）？
4. 是否已安装 Git？如果没有，需要先安装：`sudo apt install git`
