# ECMWF S2S 回报（Reforecast）数据下载

## 1. 首先填写 IRI 密钥

打开 `down_iridl.py` 文件，在开头找到：

    IRI_ACCESS_KEY = ""

把自己的 IRI Data Library Access Key 粘贴在两边的双引号中。
`run_iridl_direct.py` 会自动从 `down_iridl.py` 读取，不需要设置环境变量，也不需要在两处重复填写。

如果官网用户信息页 https://iridl.ldeo.columbia.edu/auth/userinfo 没有提供密钥，
请先在 IRI Data Library 登录并同意 S2S 数据使用条款。
IRI 较早的官方 S2S 资料说明，可向 help@iri.columbia.edu 发送邮件申请下载访问密钥。

重要：不要公开或上传包含真实密钥的 Python 文件。

## 2. 下载目录

所有数据保存于：

    /Volumes/My Passport/s2s

示例路径：

    /Volumes/My Passport/s2s/TMAX/CF/
    /Volumes/My Passport/s2s/TMAX/PF/
    /Volumes/My Passport/s2s/PRE/CF/
    /Volumes/My Passport/s2s/PRE/PF/

macOS 会检测 `/Volumes/My Passport` 是否已经挂载，避免误写入本机磁盘。
请确保移动硬盘已连接、可写，而且剩余空间充足。

## 3. 使用方法

把本 ZIP 中的两个 Python 文件放在同一个文件夹。然后运行：

    python3 -m pip install requests

先检查任务：

    python3 run_iridl_direct.py --phase 2 --variable TMAX --limit 1 --dry-run
    python3 run_iridl_direct.py --phase 2 --variable PRE --limit 1 --dry-run

填写密钥、连接硬盘后，各下载一个文件测试：

    python3 run_iridl_direct.py --phase 2 --variable TMAX --limit 1
    python3 run_iridl_direct.py --phase 2 --variable PRE --limit 1

下载所有两个阶段：

    python3 run_iridl_direct.py --workers 6

单独下载：

    python3 run_iridl_direct.py --phase 2 --variable TMAX
    python3 run_iridl_direct.py --phase 2 --variable PRE

另一种方式是 `python3 down_iridl.py`，通过本机 Motrix/aria2 RPC 发送任务。

## 4. 变量和重要提示

- 此版本只有 `.reforecast` 下载 URL，不生成 `.forecast` 实时预测任务。
- PRE = IRIDL `tp`，保留旧名称 `TP_NEW` 的兼容选项（不会同时默认重复下载）。
- TMAX = ECMWF `mx2t6`，即过去 6 小时内的 2 米最高气温，按 6 小时时效处理。
- 若要获得逐日 Tmax，需要在下载后对同一天对应的四个 6 小时段求最大值。
- 其他变量 T2M/U/V/W/Q/GHT 保留；CF 和 PF 成员 1-10 保留。
- TMAX 的具体 IRIDL 目录尚未使用个人账号验证。需要时修改 `down_iridl.py` 中的 `IRIDL_TMAX_PATH`。
- 第一次务必先用 `--limit 1` 检查登录及返回文件是否有效，再进行批量下载。
- 注意 PRE 的 `tp` 为累计降水；要得到逐日降水，应按实际累计规则计算时间差分。
