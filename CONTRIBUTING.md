# 协作方式

仓库公开可 clone。组员先 Fork，再在自己仓库开分支；把改动通过 Pull Request 提交到本仓库 main，由维护者 review 后合并。

```bash
git clone https://github.com/YOUR_ACCOUNT/preforVGGT.git
cd preforVGGT
git remote add upstream https://github.com/jiaxiangkang387/preforVGGT.git
git switch -c your-change
# 修改后运行测试
python -m pytest -q tests revision_tools/test_review_math.py
git add <changed-files>
git commit -m "fix: explain your change"
git push -u origin your-change
```

随后在 GitHub 点 Compare & pull request，目标选 jiaxiangkang387/preforVGGT 的 main。请写清问题、改动和验证；评价口径变化需给原结果及新结果对照。不要把数据、权重、预测 NPZ 或私有群资料推入 Git。

main 保留共同可运行版本；不同改动各开分支，不覆盖他人的结果。仅提出 PR 不会自动合并。
