import socket
s=socket.socket()
s.bind(("localhost",1234))
s.listen(1)
print("server")
c,addr=s.accept()
print("client")
while True:
    msg=c.recv(1024).decode()
    print("msg",msg)
    if msg=="PING":
        c.send("PONG".encode())
    elif msg.startswith("ECHO"):
        data=msg[5:]
        c.send(data.encode())
    elif msg.startswith("TALK"):
        reply=input("enter a message")
        c.send(reply.encode())
    elif msg=="bye":
        break
c.close()
s.close()