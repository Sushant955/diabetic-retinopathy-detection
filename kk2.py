import socket
s=socket.socket()
s.connect(("localhost",1235))
while True:
    msg=input("enter mesasge")
    s.send(msg.encode())
    reply=s.recv(1024).decode()
    print("rpely",reply)
    if msg=="BYE":
        break
s.close()