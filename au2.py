import socket
s=socket.socket()
s.connect(("localhost",1234))
while True:
    msg=input("enter message")
    s.send(msg.encode())
    reply=s.recv(1024).decode()
    print("reply",reply)
    if msg=="bye":
        break
s.close()