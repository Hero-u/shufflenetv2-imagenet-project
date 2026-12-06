#!/usr/bin/env python3
"""
修复本机便携版 Git 写带斜杠分支引用（如 feat/xxx）时 loose ref 丢失的问题。

症状：git commit 后 HEAD 停在旧 commit，新 commit 变成 dangling，
      git status 显示所有文件为 A，git rev-parse HEAD 报错。

原理：把 refs/heads/feat/* 的最新 commit（从 reflog 读取）写进 packed-refs，
      并按 refname 排序（Git 要求 packed-refs 按 refname 字典序排列）。

用法：在仓库根目录执行：  python scripts/fix_git_refs.py
"""
import os
import re
import subprocess
import sys


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    # 必须在仓库根目录
    if not os.path.isdir('.git'):
        print('错误：请在仓库根目录运行此脚本')
        sys.exit(1)

    head = open('.git/HEAD', encoding='utf-8').read().strip()
    m = re.match(r'ref: (.+)', head)
    if not m:
        print('HEAD 不是符号引用，无需修复')
        return
    ref = m.group(1)
    if '/' not in ref:
        print(f'当前分支 {ref} 不含斜杠，无需修复')
        return

    # 从 reflog 读取该引用的最新 commit
    reflog_path = os.path.join('.git', 'logs', ref)
    if not os.path.isfile(reflog_path):
        print(f'找不到 reflog: {reflog_path}')
        sys.exit(1)
    lines = open(reflog_path, encoding='utf-8').read().strip().splitlines()
    if not lines:
        print('reflog 为空')
        sys.exit(1)
    latest = lines[-1].split()[1]  # new sha
    print(f'分支 {ref} 最新 commit: {latest[:10]}')

    # 读取 packed-refs，更新目标引用；不存在则追加
    pf = '.git/packed-refs'
    entries = {}
    header = '# pack-refs with: peeled fully-peeled sorted'
    if os.path.isfile(pf):
        for line in open(pf, encoding='utf-8'):
            line = line.rstrip('\r\n')
            if line.startswith('#'):
                header = line
            elif line.strip():
                sha, name = line.split(' ', 1)
                entries[name] = sha
    entries[ref] = latest

    # 按 refname 排序写回（Git 要求）
    with open(pf, 'wb') as f:
        f.write((header + '\n').encode())
        for name in sorted(entries):
            f.write(f'{entries[name]} {name}\n'.encode())
    print(f'已更新 {pf}（按 refname 排序）')

    # 验证
    r = run(['git', 'rev-parse', '--short', 'HEAD'])
    print(f'验证 HEAD: {r.stdout.strip() or r.stderr.strip()}')


if __name__ == '__main__':
    main()
