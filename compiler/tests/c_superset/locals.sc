// EXEC
// SAFEC-ARGS: --compat-preprocessor
// Plain C statements and declarations inside a function (each tNN returns
// 0 under a C compiler too).
int t001() { unsigned x=3; unsigned long int y=4; short int z=5; return x==3&&y==4&&z==5?0:1; }
int t002() { long int a=1; long long int b=2; unsigned long long int c=3; signed s=-1; return a==1&&b==2&&c==3&&s==-1?0:1; }
int t007() { int m[2][2]={{1,2},{3,4}}; return m[1][0]==3?0:1; }
int t011() { char s[]="ab"; char t[5]="xy"; return s[0]=='a'&&s[2]==0&&sizeof(s)==3&&t[1]=='y'&&t[4]==0?0:1; }
int t023() { double d=0x1.8p3; return d==12.0?0:1; }
int t024() { int a=1,*p,b=2; unsafe{p=&b; return a+*p==3?0:1;} }
int t025() { int *p,q=5; unsafe{p=&q; return *p==5?0:1;} }
int t027() { int x=2; switch(x){case 1+1: return 0; default: return 1;} }
int t029() { int r=0; switch('b'){case 'a': r=1; break; case 'b': r=0; break;} return r; }
int t030() { int i,s=0; for(i=0;i<5;i++) s+=i; return s==10?0:1; }
int t031() { int s=0; for(int i=0,j=5;i<j;i++,j--) s++; return s==3?0:1; }
int t032() { int a[5]={1,2}; return a[4]==0&&a[1]==2?0:1; }
int t033() { int a[]={[2]=5,[0]=1}; return sizeof(a)==12&&a[2]==5?0:1; }
int t038() { char c='a'; c+=1; unsigned char u=200; int k=u; return c=='b'&&k==200?0:1; }
int t039() { int const n=3; const int *p; p=null; return n==3?0:1; }
int t040() { int x=5; x<<=2; x|=1; x^=3; x%=7; return x==1?0:1; }
int t041() { int x=0; do { x++; if(x==3) continue; } while(x<5); return x==5?0:1; }
int t042() { const char* s="ab" "cd"; unsafe{return s[3]=='d'?0:1;} }
int t044() { int x=1; {int x=2; if(x!=2) return 1;} return x==1?0:1; }
int t046() { int a[2][3]; a[1][2]=4; return a[1][2]==4&&sizeof a==24?0:1; }
int t048() { int x=3; int y = x > 2 ? 10 : 20; return y==10?0:1; }
int t051() { unsigned int u=~0u; return u==4294967295u?0:1; }
int t052() { long l=1L<<40; return l==1099511627776L?0:1; }
int t055() { register int r=3; return r==3?0:1; }
int t058() { goto end; end: return 0; }
int t064() { int i=0; for(const char *p="abc";;){ unsafe{ if(!*p) break; p++; } i++; } return i==3?0:1; }
int t065() { int a=1,b=2; a=3,b=4; return a==3&&b==4?0:1; }
int t066() { const char *p="a",*q="b"; const int k=2; unsafe{return *p=='a'&&*q=='b'&&k==2?0:1;} }
int t067() { int x=3; typedef int myint; myint y=4; return x+y==7?0:1; }
int t068() { struct L{int a,b;}; struct L l={1,2}; return l.a+l.b==3?0:1; }
int t069() { enum {LA=3,LB}; return LB==4?0:1; }
int t074() { char c='\101'; const char* s="\033[0m"; unsafe{return c=='A'&&s[0]==27&&s[1]=='['?0:1;} }
int t075() { char *p; char b[4]; unsafe{p=b; p[0]='z'; *(p+1)='y';} return b[0]=='z'&&b[1]=='y'?0:1; }
int t076() { int a[3]={1,2,3}; int *p; unsafe{p=a; int d=(int)(&p[2]-p); return d==2&&*(p+2)==3?0:1;} }
int t077() { int x=5; int *p; unsafe{ p=&x; *p+=1; (*p)++; } return x==7?0:1; }
int t080() { unsigned char b=255; b++; return b==0?0:1; }
int t081() { int x=0; if(x) ; else x=1; while(x<3) x++; return x==3?0:1; }
int t082() { int x=10; x = x > 5 ? x < 20 ? 1 : 2 : 3; return x==1?0:1; }
int t083() { int t=0; for(int i=0;i<3;i++) for(int j=0;j<3;j++){ if(j==1) continue; if(i==2) break; t++; } return t==4?0:1; }
int t088() { int x=07; float f=1e3f; double g=.5; return x==7&&f==1000.0f&&g==0.5?0:1; }
int main() {
    if (t001() != 0) return 1;
    if (t002() != 0) return 2;
    if (t007() != 0) return 3;
    if (t011() != 0) return 4;
    if (t023() != 0) return 5;
    if (t024() != 0) return 6;
    if (t025() != 0) return 7;
    if (t027() != 0) return 8;
    if (t029() != 0) return 9;
    if (t030() != 0) return 10;
    if (t031() != 0) return 11;
    if (t032() != 0) return 12;
    if (t033() != 0) return 13;
    if (t038() != 0) return 14;
    if (t039() != 0) return 15;
    if (t040() != 0) return 16;
    if (t041() != 0) return 17;
    if (t042() != 0) return 18;
    if (t044() != 0) return 19;
    if (t046() != 0) return 20;
    if (t048() != 0) return 21;
    if (t051() != 0) return 22;
    if (t052() != 0) return 23;
    if (t055() != 0) return 24;
    if (t058() != 0) return 25;
    if (t064() != 0) return 26;
    if (t065() != 0) return 27;
    if (t066() != 0) return 28;
    if (t067() != 0) return 29;
    if (t068() != 0) return 30;
    if (t069() != 0) return 31;
    if (t074() != 0) return 32;
    if (t075() != 0) return 33;
    if (t076() != 0) return 34;
    if (t077() != 0) return 35;
    if (t080() != 0) return 36;
    if (t081() != 0) return 37;
    if (t082() != 0) return 38;
    if (t083() != 0) return 39;
    if (t088() != 0) return 40;
    return 0;
}
