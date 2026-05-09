#include<stdio.h>
double A(int a,int b){
    double ret;
    ret=0.6*a+0.3*b;
    return ret;
}
double B(int a,int b){
    double ret;
    ret=0.4*a+0.7*b;
    return ret;
}
int main(){
    double a=0,b=7000;
    for(int i=0;i<100;i++){
        double temp1=A(a,b);
        double temp2=B(a,b);
        a=temp1;
        b=temp2;
        printf("a=%.2f, b=%.2f\n",a,b);
    }
}