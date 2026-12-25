// Draw the brand ribbon once per resize. The footage is the only moving layer.
(() => {
 const canvas=document.querySelector('#flow')
 const ctx=canvas.getContext('2d')
 const {sin,cos,PI}=Math
 let w,h
 function point(u,v,layer=0){
   const envelope=sin(Math.min(1,Math.max(0,u))*PI)**.6
   const a=(u-.23)*PI*3.06
   const y=.552-.219*sin(a-.94)+.07*cos(2*a+1)
   const twist=2*PI*(u-.5)*1.28+v*1.92+layer*2.5
   const r=(.115+.102*envelope)*(.82+.22*cos(PI*4*u))
   return [w*(u+.09*cos(twist)*envelope-.045*v),h*(y+r*sin(twist)+.077*v+.035*layer)]
 }
 function drawBase(){
   w=canvas.clientWidth; h=canvas.clientHeight
   const scale=Math.min(devicePixelRatio||1,2)
   canvas.width=w*scale; canvas.height=h*scale
   const c=ctx
   c.scale(scale,scale)
   let seed=123
   function random(){seed=seed*16807%2147483647;return seed/2147483647}
   for(let x=6;x<w;x+=26)for(let y=10;y<h;y+=26){
     c.fillStyle='rgba(120,189,241,.16)';c.fillRect(x,y,1.1,1.1)
   }
   c.globalCompositeOperation='lighter'
   for (const layer of [1,0]){
     const grad=c.createLinearGradient(0,0,w,0)
     const colors=layer?['#0e2260','#3c48bb','#7d71ec','#1163ae','#4866ee']:['#2157a3','#317efd','#4fd4ff','#6cffe2','#00b697']
     colors.forEach((color,i)=>grad.addColorStop(i/4,color))
     c.strokeStyle=grad
     for(let j=0;j<=108;j++){
       let v=j/54-1
       c.beginPath()
       for(let i=-20;i<=270;i++){
         let [x,y]=point(i/250,v,layer)
         c.lineTo(x,y)
       }
       c.lineWidth=j%13===0?1.15:.65
       c.globalAlpha=(layer?.21:.56)*(.6+.4*cos(v*7))
       if(!layer && j%12===0)c.globalAlpha=.82
       c.stroke()
     }
     for(let i=0;i<12600;i++){
       const u=random()*1.09,v=random()*2-1
       const [x,y]=point(u,v,layer)
       const spread=random()**4*h*.18
       c.globalAlpha=random()*(layer?.57:.93)
       c.fillStyle=layer?'#5987fb':u<.5?'#75baff':'#6ffdd7'
       const radius=random()**3*1.6+.32
       c.fillRect(x+(random()-.5)*spread,y+(random()-.5)*spread*2,radius,radius)
     }
   }
 }
 new ResizeObserver(drawBase).observe(canvas)
})()
