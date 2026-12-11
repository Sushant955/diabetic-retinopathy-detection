import socket
s=socket.socket()
s.bind(("localhost",1235))
s.listen(1)
print("server succcessful")
c,addr=s.accept()
print("client connected")
while True:
    msg=c.recv(1024).decode()
    print("message",msg)
    if msg=="PING":
        c.send("PONG".encode())
    elif msg.startswith("ECHO"):
        data=msg[5:]
        c.send(data.encode())
    elif msg.startswith("TALK"):
        reply=("enter message")
        c.send(reply.encode())
    elif msg=="BYE":
        break
c.close()
s.close()