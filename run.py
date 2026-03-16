str_true = "攻击@1@当地时间7日;攻击@6@当地时间8日;"
str_pred = "攻击@1@7日;攻击@6@8日;"

max_len = 0
if len(str_true) > len(str_pred):
    max_len = len(str_true)
else:
    max_len = len(str_pred)

true_token = 0
for i in range(len(str_pred)):
    if str_true[i] == str_pred[i]:
        true_token += 1
print(true_token / max_len)
