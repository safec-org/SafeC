// EXEC
// SAFEC-ARGS: --compat-preprocessor
// Plain C declarations at file scope (each tNN returns 0 under a C compiler
// too).
struct S_003{int x_003,y_003; char *p_003, c_003; int a_003[2],b_003;};
int t003() { struct S_003 s; s.x_003=1; s.y_003=2; s.b_003=3; s.c_003='a'; s.a_003[1]=4; return s.x_003+s.y_003+s.b_003+s.a_003[1]==10?0:1; }
enum E_004{A_004=1<<3,B_004,C_004=-1,D_004,F_004=A_004|2,G_004='a',H_004=~0,I_004=(A_004+B_004)*2,J_004=A_004>3?7:8};
int t004() { return (A_004==8&&B_004==9&&C_004==-1&&D_004==0&&F_004==10&&G_004==97&&H_004==-1&&I_004==34&&J_004==7)?0:1; }
enum {N_005=4,M_005=N_005*2}; int g_005[N_005];
int t005() { int a[M_005]; a[7]=1; g_005[3]=2; return a[7]+g_005[3]==3&&sizeof(a)==32?0:1; }
enum {X1_006}; enum {Y1_006=5};
int t006() { return X1_006+Y1_006==5?0:1; }
int gm_008[2][3]={{1,2,3},{4,5,6}};
int t008() { return gm_008[1][2]==6?0:1; }
struct P_009{int x_009; int a_009[3];};
int t009() { struct P_009 p={1,{1,2,3}}; struct P_009 q[2]={{1,{2,3,4}},{5,{6,7,8}}}; return p.a_009[2]+q[1].a_009[0]==9?0:1; }
struct P_010{int x_010; int a_010[3];}; struct P_010 gp_010[2]={{1,{2,3,4}},{5,{6,7,8}}};
int t010() { return gp_010[1].a_010[2]==8?0:1; }
char gs_012[]="hey"; char gt_012[2][4]={"ab","cd"};
int t012() { return sizeof(gs_012)==4&&gs_012[2]=='y'&&gt_012[1][1]=='d'?0:1; }
const char* names_013[]={"a","bc"};
int t013() { return sizeof(names_013)==16?0:1; }
const char* names_014[2]={"a","bc"};
int t014() { unsafe{ return names_014[1][1]=='c'?0:1; } }
typedef struct Node_015 {int v_015; struct Node_015* next_015;} Node_015;
int t015() { Node_015 a; Node_015 b; a.v_015=1; b.v_015=2; unsafe{a.next_015=&b; return a.next_015->v_015==2?0:1;} }
typedef struct {int a_016,b_016;} Pair_016;
int t016() { Pair_016 p={1,2}; return p.b_016==2?0:1; }
typedef int arr_t_017[4];
int t017() { arr_t_017 a; a[3]=7; return a[3]==7&&sizeof(arr_t_017)==16?0:1; }
typedef enum {RED_018,GREEN_018=5} Color_018;
int t018() { Color_018 c=GREEN_018; return c==5?0:1; }
typedef enum Shade_019 {DARK_019,LIGHT_019} Shade_019;
int t019() { Shade_019 c=LIGHT_019; enum Shade_019 d=c; return d==1?0:1; }
typedef struct Fwd_020 Fwd_020; struct Fwd_020 {int x_020;};
int t020() { Fwd_020 f; f.x_020=2; return f.x_020==2?0:1; }
typedef struct T2_021 {int x_021;} T2_021, *PT2_021;
int t021() { T2_021 t; t.x_021=1; PT2_021 p; unsafe{p=&t; return p->x_021==1?0:1;} }
typedef unsigned char u8_022; typedef unsigned u32_022;
int t022() { u8_022 a=3; u32_022 b=4; return a+b==7?0:1; }
int ga_026=1,gb_026=2; static int gc_026,gd_026=4;
int t026() { return ga_026+gb_026+gc_026+gd_026==7?0:1; }
enum E_028{A_028,B_028,C_028};
int t028() { int x=2; switch(x){case A_028: case B_028: return 1; case C_028: return 0; case A_028+7: return 2;} return 3; }
struct S_034{int a_034; struct{int b_034;} in_034;};
int t034() { struct S_034 s={.a_034=1,.in_034={.b_034=2}}; return s.in_034.b_034==2?0:1; }
struct B_035{unsigned a_035:3,b_035:5; int c_035;};
int t035() { struct B_035 b_035; b_035.a_035=5; b_035.b_035=17; b_035.c_035=1; return b_035.a_035+b_035.b_035==22?0:1; }
int f_036(void){return 4;}
int t036() { return f_036()==4?0:1; }
static int add_037(int a_037,int b_037); int add_037(int a_037,int b_037){return a_037+b_037;}
int t037() { return add_037(1,2)==3?0:1; }
struct S_043{int x_043;}; struct S_043 mk_043(int v_043){struct S_043 s_043; s_043.x_043=v_043; return s_043;}
int t043() { return mk_043(3).x_043==3?0:1; }
struct S_047{int x_047;};
int t047() { struct S_047 s=(struct S_047){.x_047=4}; return s.x_047==4?0:1; }
typedef int (*cb_049)(int); int tw_049(int x_049){return 2*x_049;} int ap_049(cb_049 f_049,int v_049){return f_049(v_049);}
int t049() { return ap_049(tw_049,4)==8?0:1; }
enum E_050{A_050,B_050=3,};
int t050() { enum E_050 e=B_050; return e==3?0:1; }
static const int tab_053[]={1,2,3};
int t053() { return sizeof(tab_053)/sizeof(tab_053[0])==3?0:1; }
int arr_054[3]={1,2,3}; int sum_054(int a_054[],int n_054){int s_054=0; int i_054; for(i_054=0;i_054<n_054;i_054++) unsafe{s_054+=a_054[i_054];} return s_054;}
int t054() { return sum_054(arr_054,3)==6?0:1; }
inline static int fi_056(int x_056){return x_056+1;}
int t056() { return fi_056(1)==2?0:1; }
struct A_057{int x_057;}; struct C_057{struct A_057 a_057; struct A_057* p_057;};
int t057() { struct C_057 c; c.a_057.x_057=3; return c.a_057.x_057==3?0:1; }
struct B_059{unsigned a_059:3; unsigned b_059:5; int c_059;}; struct B_059 gb_059={5,17,9};
int t059() { struct B_059 b_059={5,17,9}; return b_059.a_059==5&&b_059.b_059==17&&b_059.c_059==9&&gb_059.a_059==5&&gb_059.b_059==17&&gb_059.c_059==9?0:1; }
int gx_060=3; int *gp_060=&gx_060; int ga_060[3]={1,2,3}; int *gq_060=&ga_060[1]; int *gr_060=ga_060;
int t060() { unsafe{return *gp_060==3&&*gq_060==2&&*gr_060==1?0:1;} }
int f1_061(int x_061){return x_061+1;} int f2_061(int x_061){return x_061+2;} struct Op_061{const char* n_061; int (*f_061)(int);}; struct Op_061 ops_061[]={{"a",f1_061},{"b",f2_061}};
int t061() { return ops_061[1].f_061(1)==3&&ops_061[0].f_061(1)==2?0:1; }
int f1_062(int x_062){return x_062+1;} int (*gf_062)(int)=f1_062; int (*tab_062[2])(int)={f1_062,f1_062};
int t062() { return gf_062(1)==2&&tab_062[1](2)==3?0:1; }
enum E_063{A_063,B_063,C_063}; int gi_063=C_063; int gj_063=B_063+5; int gk_063=~3; int gl_063=!0; double gd_063=1.5*2.0; float gf_063=-1;
int t063() { return gi_063==2&&gj_063==6&&gk_063==-4&&gl_063==1&&gd_063==3.0&&gf_063==-1.0f?0:1; }
struct S_070{int x_070;} gs_070={4}, *gsp_070;
int t070() { return gs_070.x_070==4?0:1; }
enum Mode_071 {OFF_071,ON_071} mode_071=ON_071;
int t071() { return mode_071==1?0:1; }
static struct {int a_072; const char* n_072;} tbl_072[]={{1,"x"},{2,"y"}};
int t072() { return tbl_072[1].a_072==2&&sizeof(tbl_072)==32?0:1; }
static const struct P2_073 {int a_073;} cp_073={7};
int t073() { return cp_073.a_073==7?0:1; }
int fact_078(int n_078); int fact_078(int n_078){ return n_078<=1?1:n_078*fact_078(n_078-1); }
int t078() { return fact_078(5)==120?0:1; }
struct S_079{int x_079;}; void set_079(struct S_079 *p_079,int v_079){ unsafe{p_079->x_079=v_079;} }
int t079() { struct S_079 s; unsafe{set_079(&s,3);} return s.x_079==3?0:1; }
int v_084; void f_084(void){ static int n_084=0; n_084++; v_084=n_084; }
int t084() { f_084(); f_084(); return v_084==2?0:1; }
int g_085(int a_085[3]){ unsafe{return a_085[1];} }
int t085() { int a_085[3]={4,5,6}; return g_085(a_085)==5?0:1; }
struct S_086{char name_086[8]; int n_086;}; struct S_086 t_086[]={{"ab",1},{"cd",2}};
int t086() { return t_086[1].name_086[0]=='c'&&t_086[1].n_086==2&&t_086[0].name_086[2]==0?0:1; }
union V_087{int i_087; float f_087;}; struct T_087{int k_087; union V_087 v_087;};
int t087() { struct T_087 t; t.k_087=1; return t.k_087==1?0:1; }
int main() {
    if (t003() != 0) return 1;
    if (t004() != 0) return 2;
    if (t005() != 0) return 3;
    if (t006() != 0) return 4;
    if (t008() != 0) return 5;
    if (t009() != 0) return 6;
    if (t010() != 0) return 7;
    if (t012() != 0) return 8;
    if (t013() != 0) return 9;
    if (t014() != 0) return 10;
    if (t015() != 0) return 11;
    if (t016() != 0) return 12;
    if (t017() != 0) return 13;
    if (t018() != 0) return 14;
    if (t019() != 0) return 15;
    if (t020() != 0) return 16;
    if (t021() != 0) return 17;
    if (t022() != 0) return 18;
    if (t026() != 0) return 19;
    if (t028() != 0) return 20;
    if (t034() != 0) return 21;
    if (t035() != 0) return 22;
    if (t036() != 0) return 23;
    if (t037() != 0) return 24;
    if (t043() != 0) return 25;
    if (t047() != 0) return 26;
    if (t049() != 0) return 27;
    if (t050() != 0) return 28;
    if (t053() != 0) return 29;
    if (t054() != 0) return 30;
    if (t056() != 0) return 31;
    if (t057() != 0) return 32;
    if (t059() != 0) return 33;
    if (t060() != 0) return 34;
    if (t061() != 0) return 35;
    if (t062() != 0) return 36;
    if (t063() != 0) return 37;
    if (t070() != 0) return 38;
    if (t071() != 0) return 39;
    if (t072() != 0) return 40;
    if (t073() != 0) return 41;
    if (t078() != 0) return 42;
    if (t079() != 0) return 43;
    if (t084() != 0) return 44;
    if (t085() != 0) return 45;
    if (t086() != 0) return 46;
    if (t087() != 0) return 47;
    return 0;
}
