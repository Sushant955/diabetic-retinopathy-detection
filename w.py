import hashlib
users={}
for i in range(3):
    u=input("enter message")
    p=input("enter message")
    users[u]=hashlib.sha256(p.encode()).hexdigest()
    print("successful")
for i in range(2):
    u=input("enter message")
    p=input("enter message")
    if u in users and users[u]==hashlib.sha256(p.encode()).hexdigest():
        print("login successful")
        f=open("sample.txt","r")
        print(f.read())
        f.close()
        break
    else:
        print("not connected")
else:
    print("account locked")