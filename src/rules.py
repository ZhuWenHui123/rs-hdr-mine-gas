"""Rule channel keyword sets for the dual-channel intent router (RS-HDR).

Each key is an agent name; values are the keyword lists used to build the
rule-channel prior. Keywords are matched as substrings on the lower-cased
query, exactly as described in the paper: n_i is the number of matched
keywords for agent i, and the rule-channel score is n_i divided by the total
number of matches over the three agents.
"""

RULES = {
    "gas_analysis_agent": [
        "瓦斯", "传感器", "T0", "T1", "T2", "甲烷", "一氧化碳", "温度", "湿度", "探头", "监测仪",
        "浓度", "预测", "趋势曲线", "数据", "读数", "极值", "波动", "对比", "斜率", "涌出量", "平均数据",
        "报警", "超限", "掉线", "在线率", "断线", "风量", "风井", "吹散", "峰值", "故障",
    ],
    "YOLO_agent": [
        "监控", "摄像头", "视频", "画面", "视觉", "扫描", "看一眼", "检测", "识别", "夜视增强",
        "煤矿工人", "安全帽", "采煤机", "皮带", "大块煤炭", "牵引绳", "黑影",
        "液压支架", "液压支架00", "液压支架90", "液压支架30-60", "液压支架60-90", "护帮板", "液压支架异常",
        "跌倒", "弯腰", "倚靠", "翻越", "站立", "就坐", "行走", "操作", "卡顿",
    ],
    "enhanced_coal_mine_rag_agent": [
        "规程", "标准", "手册", "规定", "制度", "规范",
        "三违", "严重三违", "一般三违", "安全管理红线", "安全操作红线",
        "过五关", "过三关", "A套", "B套", "复岗考试", "亲情帮教", "观察巩固关", "保证承诺",
        "控制措施", "罚款", "负激励", "考核", "连带考核", "提级处理", "核定", "包庇", "互保联保", "入井安全确认",
        "检身", "争议",
    ],
}

AGENTS = list(RULES.keys())
FALLBACK_AGENT = "fallback_agent"
