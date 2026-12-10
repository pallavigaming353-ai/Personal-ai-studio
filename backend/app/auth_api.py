"""ASTRA login, current-session and logout endpoints."""
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, EmailStr, Field
from threading import Lock
from time import monotonic
from . import auth_store
router=APIRouter(prefix="/api/auth",tags=["authentication"])
SESSION_COOKIE="astra_session"; CSRF_COOKIE="astra_csrf"
_LOGIN_ATTEMPTS={}; _LOGIN_LOCK=Lock()
def _allow_login_attempt(client_ip):
    now=monotonic()
    with _LOGIN_LOCK:
        recent=[stamp for stamp in _LOGIN_ATTEMPTS.get(client_ip,[]) if now-stamp<900]
        if len(recent)>=8:
            _LOGIN_ATTEMPTS[client_ip]=recent
            return False
        recent.append(now); _LOGIN_ATTEMPTS[client_ip]=recent
        return True
def _clear_login_attempts(client_ip):
    with _LOGIN_LOCK: _LOGIN_ATTEMPTS.pop(client_ip,None)
class LoginRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    email: EmailStr
    password: str=Field(min_length=1,max_length=256)
def _secure(request):
    forwarded=request.headers.get("x-forwarded-proto","").split(",",1)[0].strip().lower()
    return request.url.scheme=="https" or forwarded=="https"
@router.post("/login")
def login(payload:LoginRequest,request:Request,response:Response):
    if not auth_store.auth_is_configured(): raise HTTPException(503,"ASTRA login is not configured. Set ASTRA_ADMIN_EMAIL and ASTRA_ADMIN_PASSWORD.")
    client_ip=request.client.host if request.client else "unknown"
    if not _allow_login_attempt(client_ip): raise HTTPException(429,"Too many sign-in attempts. Try again in 15 minutes.")
    user=auth_store.authenticate(str(payload.email),payload.password)
    if not user: raise HTTPException(401,"Invalid email or password.")
    _clear_login_attempts(client_ip)
    token,csrf,expires=auth_store.create_session(user["id"]); secure=_secure(request); same_site="none" if secure else "lax"
    response.set_cookie(SESSION_COOKIE,token,max_age=604800,httponly=True,secure=secure,samesite=same_site,path="/")
    response.set_cookie(CSRF_COOKIE,csrf,max_age=604800,httponly=False,secure=secure,samesite=same_site,path="/")
    response.headers["Cache-Control"]="no-store"
    return {"authenticated":True,"email":user["email"],"expires_at":expires,"csrf_token":csrf}
@router.get("/me")
def me(request:Request,response:Response):
    response.headers["Cache-Control"]="no-store"
    if not auth_store.auth_is_configured(): return {"authenticated":False,"setup_required":True}
    session=auth_store.get_session(request.cookies.get(SESSION_COOKIE))
    if not session: return {"authenticated":False,"setup_required":False}
    return {"authenticated":True,"email":session["email"],"expires_at":session["expires_at"],"csrf_token":request.cookies.get(CSRF_COOKIE,"")}
@router.post("/logout")
def logout(request:Request,response:Response):
    token=request.cookies.get(SESSION_COOKIE); session=auth_store.get_session(token)
    if session:
        csrf=request.headers.get("x-astra-csrf") or request.cookies.get(CSRF_COOKIE)
        if not auth_store.csrf_is_valid(session,csrf): raise HTTPException(403,"CSRF validation failed.")
        auth_store.revoke_session(token)
    secure=_secure(request); same_site="none" if secure else "lax"
    response.delete_cookie(SESSION_COOKIE,path="/",secure=secure,httponly=True,samesite=same_site)
    response.delete_cookie(CSRF_COOKIE,path="/",secure=secure,httponly=False,samesite=same_site)
    response.headers["Cache-Control"]="no-store"
    return {"authenticated":False,"logged_out":True}
