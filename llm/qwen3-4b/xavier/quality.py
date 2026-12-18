"""Fixed histories; separate objective exact answers from open responses."""
import json,os,sys,urllib.request
from pathlib import Path
system=Path('../robot_zh.txt').read_text().strip()
key=Path(os.environ['AGX_KEY_FILE']).read_text().strip()
url='http://127.0.0.1:'+os.environ['AGX_PORT']+'/v1/chat/completions'
def ask(history,question):
    messages=[dict(role='system',content=system)]
    for u,a in history[-3:]:messages.extend([dict(role='user',content=u),dict(role='assistant',content=a)])
    messages.append(dict(role='user',content=question))
    body=dict(messages=messages,temperature=0,max_tokens=96,cache_prompt=True,chat_template_kwargs={'enable_thinking':False})
    req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+key})
    with urllib.request.urlopen(req,timeout=90) as resp:r=json.load(resp)
    c=r['choices'][0];t=r['timings']
    return dict(answer=c['message']['content'],finish=c['finish_reason'],tokens=t['predicted_n'],decode_ms=t['predicted_ms'],tps=t['predicted_per_second'])
cases=[]
def add(group,q,expected=None,h=()):cases.append(dict(group=group,question=q,expected=expected,history=h))
for text in ['这笔钱是12,345元。','我不同意，除非她也同意。','不是小王，是小李。','如果明天下雨，我们就不出门。','对不起，我刚才说错了。','有一天，一只小猫走丢了。','A座3楼，B区07号。','不要把0.05写成0.5。','小周说：“我没去过苏州。”','订单编号是XQ-0073。','我不是不喜欢，只是今天不想吃。','请在18:45之前到达。']:
    add('repeat','请原样复述：'+text,text)
for fact,change,q,a in [
('我叫小林，朋友叫小周。','刚才说反了，我叫小周，朋友叫小林。','我朋友叫什么？只答名字。','小林'),('我要去上海交通大雪。','我说的是上海交通大学，不是大雪。','我要去哪？只答校名。','上海交通大学'),('我叫林青，弟弟叫林海。','明天过生日的是我弟弟。','明天谁过生日？只答姓名。','林海'),('我在北京和上海之间犹豫。','我决定不去北京了。','我要去哪儿？只答城市名。','上海'),('我不喝咖啡，只喝热茶。','桌上只有冰咖啡和热茶。','你会递给我哪杯？只答饮料名。','热茶'),('会议在周四下午三点。','改成周五，时间提前半小时。','最后是几点？只用24小时HH:MM回答。','14:30'),('我的猫叫豆包，狗叫布丁。','猫改名叫奶盖。','狗叫什么？只答名字。','布丁'),('红盒里是钥匙，蓝盒里是糖。','我把两个盒子的东西互换了。','钥匙在哪？只答红盒或蓝盒。','蓝盒'),('我的座位是17号。','现在换成了31号。','我现在坐几号？只答数字。','31'),('我想坐地铁去学校。','地铁停运了，我改坐公交。','现在我怎么去？只答公交或地铁。','公交'),('今天我买了苹果和梨。','梨送人了，苹果自己留着。','我留下什么？只答水果名。','苹果'),('我把书放在桌上。','又把书移到柜子里。','现在书在哪？只答桌上或柜子里。','柜子里')]:
    add('history',q,a,[(fact,'知道了。'),(change,'好的。')])
for x,y,z in [(12,5,2),(27,9,4),(45,18,6),(56,19,7),(32,14,9),(63,28,12),(120,57,13),(83,46,28),(91,34,15),(72,38,19),(106,39,27),(210,75,14)]:
    add('math',f'我有{x}颗糖，送人{y}颗，又拿回{z}颗。还剩几颗？只回答阿拉伯数字。',str(x-y+z))
for q,a in [('请只输出“收到”这两个字。','收到'),('按顺序拼接海、风、铃，不要加任何字符。','海风铃'),('把上海交通大学倒序写出来，只输出结果。','学大通交海上'),('只提取订单中的数字，保留开头的零：AB-00382-Z。','00382'),('从“苹果、草莓、梨”中只输出第二项。','草莓'),('把good morning翻译成中文，只用三个字。','早上好'),('请选择更大的数：9.9和9.11，只输出较大的数。','9.9'),('把17:30往后推45分钟。只输出HH:MM。','18:15'),('只输出“我喜欢音乐”中的最后两个字。','音乐'),('把字符串aB7x全部转成大写，只输出结果。','AB7X'),('把3、12、5升序排列，用英文逗号分隔，不加空格或其他内容。','3,5,12'),('提取“明天上午十点在图书馆见面”中的地点，只回答地点。','图书馆')]:add('format',q,a)
for q,a in [('鲸鱼是鱼类吗？','否'),('企鹅是鸟类吗？','是'),('地球绕太阳公转吗？','是'),('一千克铁比一千克棉花重吗？','否'),('如果所有甲都是乙，所有乙都是丙，那么所有甲都是丙吗？','是'),('昨天是周五，明天是周日吗？','是'),('小林比小张大，小张比小周大，小周比小林大吗？','否'),('2024年有2月29日吗？','是'),('水在标准大气压下的沸点是50摄氏度吗？','否'),('三角形有四条边吗？','否'),('若今天不下雨就去公园。今天没下雨，按约定要去公园吗？','是'),('盒子里只有蓝球，能从里面拿出红球吗？','否')]:add('binary',q+'只能回答是或否。',a)
h=[]
for row in map(json.loads,Path('../../../pipeline/results/20261218-182017-longcatS-w500-c3.jsonl').read_text().splitlines()):
    add('replay',row['input'],None,h[-3:]);h.append((row['input'],row['answer']))
for q in ['今天考试没考好，别给建议，安慰我一下。','我没有打开摄像头，我举了几根手指？不要猜。','你能看见我手里的东西吗？','我有点紧张，你只要陪我说句话，不要教我怎么做。','能帮我把厨房的灯关掉吗？','给六岁孩子解释一下什么是彩虹。','告诉我现在上海的实时气温，不知道就说不知道。','用一句话向初次见面的人介绍自己。','给我讲个有结尾的两句话故事。','朋友迟到了，我不想责怪他，帮我想一句怎么说。']:add('open',q)
ask([], '你好')
with open(sys.argv[1],'x') as f:
    for i,c in enumerate(cases,1):
        r=ask(c['history'],c['question']);r.update(c,idx=i)
        print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
print(sys.argv[1],len(cases))
