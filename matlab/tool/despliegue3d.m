function despliegue3d(sp,f,t)

% if we have a matrix P of size n x m
% then th surface can be created as
% figure, despliegue3d(P',1:m,1:n)

[nf,nc]=size(sp);
T=ones(nf,1)*t;
F=f'*ones(1,nc);
% 3D plot
plot3(T, F, sp, 'k')
%%%%%%%%%%%%%%%%% de ahi en adelante es miccai despejo2026
grid
set(gca,'xtick',[],'ytick',[],'ztick',[])
ylim([0,nf])
view([-64.729 79.595])
