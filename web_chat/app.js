const $=id=>document.getElementById(id), el=(tag,txt)=>{let n=document.createElement(tag);if(txt!=null)n.textContent=txt;return n}
const paths={
plus:'M12 5v14M5 12h14',close:'M6 6l12 12M6 18L18 6',menu:'M3 6h18M3 12h18M3 18h18',
grid:'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
learn:'M3 5Q8 3 12 6Q16 3 21 5v15q-5-2-9 0q-4-2-9 0zM12 6v14',
download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
math:'M4 7h7M7.5 3.5v7M15 7h6M4 15l6 6M10 15l-6 6M15 16h6M15 20h6',
code:'M7 6l-6 6 6 6M17 6l6 6-6 6M14 4l-4 16',
image:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M3 17l5-5 4 4 4-5 5 6M14 8a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0',
clip:'M20 11l-9 9a6 6 0 0 1-8-8l10-10a4 4 0 0 1 6 6L9 18a2 2 0 0 1-3-3l9-9',
up:'M12 20V4M5 11l7-7 7 7',lock:'M6 10h12v11H6zM8 10V7a4 4 0 1 1 8 0v3',
chat:'M4 4h16v14H9l-5 3z',copy:'M8 8h12v13H8zM4 16V3h12',voice:'M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8M19 5q7 7 0 14',
trash:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7'}
function icon(name){
 let s=document.createElementNS('http://www.w3.org/2000/svg','svg')
 for(const [key,v] of Object.entries({viewBox:'0 0 24 24',width:18,height:18,fill:'none',stroke:'currentColor','stroke-width':1.8,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true'}))s.setAttribute(key,v)
 let p=document.createElementNS(s.namespaceURI,'path');p.setAttribute('d',paths[name]);s.append(p);return s
}
document.querySelectorAll('[data-icon]').forEach(b=>b.prepend(icon(b.dataset.icon)))
// Particle globe with twisted latitudes
const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d')
function globe(t){
 ctx.clearRect(0,0,640,410)
 let glow=ctx.createRadialGradient(320,204,25,320,204,205)
 glow.addColorStop(0,'#ede7ff');glow.addColorStop(.62,'#e7e3ff9c');glow.addColorStop(1,'#f9faff00')
 ctx.fillStyle=glow;ctx.fillRect(0,0,640,410)
 for(let i=0;i<75;i++){
 let a=Math.PI*(i+.5)/75,n=Math.round(155*Math.sin(a))
 for(let j=0;j<n;j++){
 let b=2*Math.PI*j/n+t*.00018+.6*Math.sin(4*a+t*.0004)
 let r=150+Math.sin(b*3+5*a+t*.0007)*16*Math.sin(a)
 let x=r*Math.sin(a)*Math.cos(b),y=r*Math.cos(a),z=r*Math.sin(a)*Math.sin(b)
 let u=.81*x+.586*y,v=.81*y-.586*x
 ctx.fillStyle='hsla('+(252+.12*v-.09*u)+',84%,'+(53+u*.053)+'%,'+(.54+z*.0027)+')'
 ctx.beginPath();ctx.arc(320+u,203+v,1.9+z*.005,0,7);ctx.fill()
 }}
}
globe(0)
if(!matchMedia('(prefers-reduced-motion: reduce)').matches)setInterval(()=>{if(!$('welcome').hidden&&!document.hidden)globe(performance.now())},100)
let chats=[],active,busy=false,ready=false,attachment=null,smart=true,latest=null
const input=$('input'),modal=document.querySelector('dialog')
try{chats=JSON.parse(localStorage.getItem('kain.chats')||'[]')}catch{}
function note(t){$('error').textContent=t}
function persist(){try{localStorage.setItem('kain.chats',JSON.stringify(chats.filter(c=>c.messages.length)))}catch{note('This browser could not save chat history.')}}
function btn(name,title,action){let b=el('button');b.title=title;b.setAttribute('aria-label',title);b.append(icon(name));b.onclick=action;return b}
function sidebar(){
 $('recent').replaceChildren()
 for(const c of chats){
 let row=el('div'),title=c.messages[0]?.text.slice(0,55)||'New chat'
 if(c===active)row.className='current'
 let pick=btn('chat',title,()=>{if(!busy)select(c)})
 pick.append(el('span',title));row.append(pick,btn('trash','Delete chat',()=>{
 if(!busy&&confirm('Delete this conversation from this browser?')){
 chats=chats.filter(v=>v!==c);persist();if(active===c)select(chats[0]);else sidebar()
 }}));$('recent').append(row)
 }}
function render(){
 $('welcome').hidden=active.messages.length>0
 $('log').replaceChildren()
 for(const msg of active.messages){
 let item=el('article');item.className=msg.role
 if(msg.role==='user')item.textContent=msg.text
 else{
 let label=el('b',msg.label||'KAIN')
 let text=el('div',msg.text)
 item.append(label,text)
 if(!msg.pending){
 let copy=btn('copy','Copy answer',async()=>{try{await navigator.clipboard.writeText(msg.text);copy.textContent='Copied'}catch{note('Select the text to copy it.')}})
 item.append(copy)
 if(window.speechSynthesis)item.append(btn('voice','Read aloud or stop',()=>{
 let s=window.speechSynthesis;if(s.speaking){s.cancel();return}
 const voice=s.getVoices().find(v=>v.localService&&v.lang.startsWith('en'))
 if(!voice){note('No local English voice is available.');return}
 let a=new SpeechSynthesisUtterance(msg.text);a.voice=voice;s.speak(a)
 }))
 }}
 $('log').append(item)
 }
 sidebar();$('scroll').scrollTop=$('scroll').scrollHeight
}
function select(c){
 chats=chats.filter(x=>x.messages.length||x===c)
 if(!c){c={messages:[]};chats.unshift(c)}
 active=c;document.body.classList.remove('open');input.value='';note('');clearImage();render();input.focus()
}
function update(){
 $('send').disabled=!ready||busy||!(attachment||input.value.trim())
 for(let id of ['new','attach','tools','model','smart','neural','memory','skills','remove'])$(id).disabled=busy
 input.disabled=busy||!!attachment
 $('export').disabled=busy||!active.messages.length
 $('smart').classList.toggle('active',smart);$('neural').classList.toggle('active',!smart)
}
async function post(path,data){
 let res=await fetch('/api/'+path,{method:'POST',headers:{'X-Kain':'chat','Content-Type':data instanceof File?data.type:'application/json'},body:data instanceof File?data:JSON.stringify(data)})
 let r=await res.json()
 if(!res.ok)throw Error(r.error||'KAIN could not process that request.')
 return r
}
async function statusCheck(){
 try{
 let s=await (await fetch('/api/status')).json();latest=s
 ready=s.state==='ready'&&!s.stopped
 $('health').textContent=s.stopped?'Safety stop':ready?'Model ready':s.state==='error'?'Choose another model':'Loading model…'
 $('device').textContent=s.params?(s.params/1e6).toFixed(2)+'M parameters · CPU':'On this computer'
 if(!$('model').options[0].value.includes('Master')){
 $('model').replaceChildren(...s.models.map((name,i)=>new Option(['KAIN 100M','KAIN Instant','Foundation'][i],name)))}
 if(!busy&&s.model)$('model').value=s.model
 if(!ready)note(s.stopped?'KAIN’s safety stop is active.':$('health').textContent)
 else if(['Loading model…','KAIN’s safety stop is active.','Server offline. Reopen the dashboard launcher.','Choose another model'].includes($('error').textContent))note('')
 }catch{ready=false;$('health').textContent='Offline';note('Server offline. Reopen the dashboard launcher.')}
 document.body.classList.toggle('online',ready);update()
}
$('model').onchange=async()=>{
 busy=true;update();note('Switching model…')
 try{await post('model',{model:$('model').value});note('');select()}catch(e){note(e.message)}
 finally{busy=false;await statusCheck()}
}
function clearImage(){attachment=null;$('preview').hidden=true;$('file').value='';let im=$('preview').querySelector('img');if(im.src)URL.revokeObjectURL(im.src);im.removeAttribute('src');update()}
$('remove').onclick=clearImage
$('draw').onclick=$('attach').onclick=()=>$('file').click()
$('file').onchange=()=>{
 let f=$('file').files[0];if(!f)return
 if(f.size>8388608){note('Choose an image smaller than 8 MB.');return}
 attachment=f;$('preview').hidden=false;$('preview').querySelector('img').src=URL.createObjectURL(f)
 $('preview').querySelector('span').textContent=f.name;note('Send to check dimensions, colors and simple shapes.');update()
}
$('composer').onsubmit=async e=>{
 e.preventDefault()
 if($('send').disabled)return
 const image=attachment, prompt=image?'Image · '+image.name:input.value.trim()
 let history=active.messages.filter(m=>m.role==='bot'&&m.context).slice(-3).map(m=>[m.context,m.text.slice(0,2000)])
 busy=true;note('');if(!image)input.value='';clearImage();input.style.height=''
 chats=[active,...chats.filter(c=>c!==active)]
 active.messages.push({role:'user',text:prompt},{role:'bot',text:'Thinking…',pending:true});render()
 try{
 const r=await post(image?'image':'chat',image||{prompt,history,smart})
 active.messages.pop();active.messages.push({role:'bot',text:r.reply,label:image?'KAIN · Vision':'KAIN',context:image||prompt.startsWith('/')?null:prompt})
 persist()
 }catch(err){active.messages.splice(-2);if(!image)input.value=prompt;note(err.message)}
 finally{busy=false;render();update();input.focus()}
}
input.oninput=()=>{input.style.height='auto';input.style.height=input.scrollHeight+'px';update()}
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('composer').requestSubmit()}}
function draft(t){clearImage();input.value=t;input.oninput();input.focus();document.body.classList.remove('open')}
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>draft(b.dataset.prompt))
$('new').onclick=()=>select()
$('smart').onclick=()=>{smart=true;update()}
$('neural').onclick=()=>{smart=false;update()}
$('menu').onclick=()=>document.body.classList.add('open')
$('close').onclick=$('shade').onclick=()=>document.body.classList.remove('open')
$('dismiss').onclick=()=>modal.close()
function dialog(title,desc){modal.querySelector('h2').textContent=title;$('detail').replaceChildren(el('p',desc));modal.showModal()}
$('skills').onclick=$('tools').onclick=()=>{
 dialog('Skills','Pick an example to edit before sending.')
 for(let [title,t] of [['Calculate','What is 15% of 400?'],['Draft an email','/write Maya | meeting on Friday'],['Python example','/code average'],['Recipe','/cook salad'],['Suggest a skill','/suggest write a letter'],['Experimental instruction','/lesson Repeat exactly: river moon tree'],['Forget a saved fact','/forget ']]){
 let b=el('button',title);b.onclick=()=>{modal.close();draft(t)};$('detail').append(b)}
}
$('memory').onclick=()=>{
 dialog('Teach KAIN','Save an exact question and answer on this PC. Use Smart chat to recall it. Keep passwords out of chat.')
 let q=el('input'),a=el('input'),b=el('button','Save locally')
 q.placeholder='Question';a.placeholder='Answer';q.maxLength=400;a.maxLength=900;b.className='primary'
 $('detail').append(q,a,b)
 b.onclick=async()=>{
 if(!q.value.trim()||!a.value.trim()||q.value.includes('|')||q.value.trim().startsWith('/')){q.placeholder='Enter a plain question';q.focus();return}
 b.disabled=true
 try{let r=await post('chat',{prompt:'/teach '+q.value.trim()+' | '+a.value.trim()});modal.close();note(r.reply)}catch(e){note(e.message);modal.close()}finally{b.disabled=false}
 }}
$('export').onclick=()=>{
 let a=el('a');a.href=URL.createObjectURL(new Blob([active.messages.map(m=>(m.role==='user'?'You':'KAIN')+'\n'+m.text).join('\n\n')],{type:'text/plain'}));a.download='KAIN-chat.txt';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
select(chats[0]);statusCheck();setInterval(statusCheck,5000)
