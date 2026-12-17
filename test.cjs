const fs=require('fs'),assert=require('assert')
// A minimal stand-in for the page: elements remember what is set on them, drawing calls do nothing.
const noop=()=>{},pixels=new Uint8Array(320*320*4)
const brush=new Proxy({getImageData:()=>({data:pixels}),createImageData:()=>({data:[]})},{get:(o,k)=>o[k]||noop,set:()=>true})
class Element{
 constructor(){this.children=[];this.style={setProperty:noop};this.attributes={}}
 append(...nodes){this.children.push(...nodes)}
 replaceChildren(...nodes){this.children=nodes}
 setAttribute(name,value){this.attributes[name]=String(value)}
 getContext(){return brush}
 setPointerCapture(){}
 getBoundingClientRect(){return {left:0,top:0,width:320,height:320}}
}
let els={},document={documentElement:{},createElement:()=>new Element(),createElementNS:()=>new Element(),getElementById:id=>els[id]??=new Element()}
let matchMedia=()=>({matches:false}),requestAnimationFrame=noop
eval(fs.readFileSync('Digits.html','utf8').split('<script>')[1].split('</script>')[0]+ `
console.log(errors,index,$('num').textContent,$('score').textContent)

// Model and training replay
assert.equal(errors.length,8)
assert.equal(checkpoints.length,46)
assert.deepStrictEqual(checkpoints[45],U)
$('run').onclick();assert.equal(epoch,0);$('run').onclick();assert.equal(interval,null)
for(let n=0;n<=45;n++){$('seek').oninput({target:{value:n}});assert.equal(epoch,n)}
$('heat').getBoundingClientRect=()=>({width:900,height:200,left:0,top:0})
$('heat').onpointerdown({clientX:140,clientY:70});assert.equal(unit,2);assert.equal(digit,3)
assert.equal($('weight').textContent,signed(U[2][3],5))
head=12.5;moveHead();assert.equal(plots.loss.dot.attributes.cy,String(plots.loss.y((losses[12]+losses[13])/2)))

// Opens on a labelled sample. The answer waits until the signal reaches the last layer.
assert.equal(prediction,model.labels[45]);assert.equal($('verdict').className,'pending')
frame(wave.start+400);assert.equal($('verdict').className,'pending')
frame(wave.start+1000);assert.equal($('verdict').className,'')
frame(wave.start+5000);assert.equal(wave,null)

// Every hidden activation equals max(0, inputs + bias)
for(const l of [1,2])layers[l].forEach((v,i)=>assert(Math.abs(v-Math.max(0,weights[l-1].reduce((s,row,k)=>s+row[i]*layers[l-1][k],biases[l-1][i])))<1e-9))
setFocus({l:1,i:4},true);assert.equal($('probename').textContent,'Layer 1, neuron 5');unpin();assert.equal($('probe').hidden,true)

// Drawing, undo and history
$('clear').onclick();assert.equal(prediction,-1)
for(let y=40;y<270;y++)for(let x=140;x<174;x++)pixels[4*(320*y+x)+3]=255
const stroke=()=>{pad.onpointerdown({button:0,clientX:150,clientY:60});pad.onpointerup()}
for(let i=0;i<7;i++){
 for(let j=0;j<2;j++)stroke()
 assert.equal(tests.length,Math.min(i+1,5));assert.equal($('history').children.length,5)
 assert.equal(tests[0].prediction,String(prediction));assert.equal(tests[0].strokes.length,2)
 document.onkeydown({key:'c'})
 assert.equal(prediction,-1)
}
stroke();stroke();undo();assert.equal(strokes.length,1);assert.equal(tests.length,5)
undo();assert.equal(prediction,-1);assert.equal(tests.length,4)

// One digit: the frame follows the crop, and the history and screen reader get the answer
stroke();assert.equal(bracket.className.includes('on'),true);assert.equal($('say').textContent,'Read as '+prediction+', '+percent(layers[3][prediction])+' sure')
assert.equal(answer(),String(prediction));assert.equal(certainty(),layers[3][prediction]);$('clear').onclick();assert.equal(crop,null)

// Demo, mistakes and samples
play.onclick();assert(timer!==null);play.onclick();assert.equal(timer,null)
play.onclick();$('clear').onclick();assert.equal(timer,null)
for(let i=0;i<8;i++){$('wrong').onclick();assert.notEqual($('num').textContent,model.labels[errors[i]]);assert.equal($('truth').className,'wrong')}
$('clear').onclick();assert.equal($('num').textContent,'–')
$('next').onclick();assert.notEqual(prediction,-1)
fs.writeFileSync('pred.json',JSON.stringify(reads))
`)
