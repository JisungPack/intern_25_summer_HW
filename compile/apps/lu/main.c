#include <stdio.h>
#include <unistd.h>

#define IN_H 10
#define IN_W 10
#define KERNEL_SIZE 3
#define OUT_H (IN_H - KERNEL_SIZE + 1) 
#define OUT_W (IN_W - KERNEL_SIZE + 1) 
#define IN_SIZE (IN_H * IN_W) 
#define KERNEL_SIZE_TOTAL (KERNEL_SIZE * KERNEL_SIZE) 
#define OUT_SIZE (OUT_H * OUT_W) 
#define STRIDE 1

static inline uint64_t rdcycle()
{
  uint64_t cycle;
  asm volatile ("rdcycle %0" : "=r"(cycle));
  return cycle;
}

static inline uint64_t rdinstret()
{
  uint64_t instret;
  asm volatile ("csrr %0, 0xC02":"=r"(instret)); 
  return instret;

}static inline uint64_t rd_mhpmcounter3() // add
{ 
  uint64_t add;
  asm volatile ("csrr %0, 0xC03":"=r"(add)); 
  return add; 
}
static inline uint64_t rd_mhpmcounter4() // mul
{ 
  uint64_t mul;
  asm volatile ("csrr %0, 0xC04":"=r"(mul)); 
  return mul; 
}
static inline uint64_t rd_mhpmcounter5() // load
{ 
  uint64_t load;
  asm volatile ("csrr %0, 0xC05":"=r"(load)); 
  return load; 
} 
static inline uint64_t rd_mhpmcounter6() // store
{ 
  uint64_t store;
  asm volatile ("csrr %0, 0xC06":"=r"(store)); 
  return store; 
}

static inline uint64_t rd_mhpmcounter7() // branch
{ 
  uint64_t branch;
  asm volatile ("csrr %0, 0xC07":"=r"(branch)); 
  return branch; 
}
static inline uint64_t rd_mhpmcounter8() // branch_exec
{ 
  uint64_t branch_exec;
  asm volatile ("csrr %0, 0xC08":"=r"(branch_exec)); 
  return branch_exec; 
}
static inline uint64_t rd_mhpmcounter9() // branch_taken
{ 
  uint64_t branch_taken;
  asm volatile ("csrr %0, 0xC09":"=r"(branch_taken)); 
  return branch_taken; 
}
static inline uint64_t rd_mhpmcounter10() // branch_not_taken
{ 
  uint64_t branch_not_taken;
  asm volatile ("csrr %0, 0xC0A":"=r"(branch_not_taken)); 
  return branch_not_taken; 
}
static inline uint64_t rd_mhpmcounter11() // btb_hit
{ 
  uint64_t btb_hit;
  asm volatile ("csrr %0, 0xC0B":"=r"(btb_hit)); 
  return btb_hit; 
}
static inline uint64_t rd_mhpmcounter12() // btb_miss
{ 
  uint64_t btb_miss;
  asm volatile ("csrr %0, 0xC0C":"=r"(btb_miss)); 
  return btb_miss; 
}

static inline uint64_t rd_mhpmcounter13() // control_hazard
{ 
  uint64_t control_hazard;
  asm volatile ("csrr %0, 0xC0D":"=r"(control_hazard)); 
  return control_hazard; 
}
static inline uint64_t rd_mhpmcounter14() // data_hazard
{ 
  uint64_t data_hazard;
  asm volatile ("csrr %0, 0xC0E":"=r"(data_hazard)); 
  return data_hazard; 
}
static inline uint64_t rd_mhpmcounter15() // structure_hazard
{ 
  uint64_t structure_hazard;
  asm volatile ("csrr %0, 0xC0F":"=r"(structure_hazard)); 
  return structure_hazard; 
}

size_t itoa_custom(char *buffer, int value)
{
    char temp_buffer[12]; 
    int i = 0;
    int is_negative = 0;
    size_t len = 0;

    if (value == 0) {
        buffer[0] = '0';
        buffer[1] = '\0';
        return 1;
    }

    if (value < 0) {
        is_negative = 1;
        value = -value;
    }

    while (value > 0) {
        temp_buffer[i++] = (value % 10) + '0';
        value /= 10;
    }

    if (is_negative) {
        temp_buffer[i++] = '-';
    }

    len = i;
    while (i > 0) {
        buffer[len - i] = temp_buffer[i - 1];
        i--;
    }
    buffer[len] = '\0'; 
    return len;
}

static inline int conv3x3_at(const int *in_base, const int *wgt, int stride)
{
    int acc = 0;

    acc += in_base[0] * wgt[0];
    acc += in_base[1] * wgt[1];
    acc += in_base[2] * wgt[2];

    acc += in_base[stride + 0] * wgt[3];
    acc += in_base[stride + 1] * wgt[4];
    acc += in_base[stride + 2] * wgt[5];

    acc += in_base[2 * stride + 0] * wgt[6];
    acc += in_base[2 * stride + 1] * wgt[7];
    acc += in_base[2 * stride + 2] * wgt[8];

    return acc;
}

int in[IN_SIZE] = 
{
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 1, 1, 1, 1, 1, 1, 1, 1, 0,
  0, 1, 2, 2, 2, 2, 2, 2, 1, 0,
  0, 1, 2, 3, 3, 3, 3, 2, 1, 0,
  0, 1, 2, 3, 4, 4, 3, 2, 1, 0,
  0, 1, 2, 3, 4, 4, 3, 2, 1, 0,
  0, 1, 2, 3, 3, 3, 3, 2, 1, 0,
  0, 1, 2, 2, 2, 2, 2, 2, 1, 0,
  0, 1, 1, 1, 1, 1, 1, 1, 1, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

int wgt[KERNEL_SIZE_TOTAL] = 
{
  1, 1, 1,
  1, 1, 1,
  1, 1, 1
};

int out[OUT_SIZE] = {0};

void conv2d_lu(int bias)
{
  int h, w;
  for (h = 0; h < OUT_H; h += STRIDE) {
    for (w = 0; w < OUT_W; w += STRIDE) {
      int base_idx = h * IN_W + w;
      int acc = conv3x3_at(&in[base_idx], wgt, IN_W) + bias;
      out[h * OUT_W + w] = acc;
    }
  }
}

int main()
{
  int bias = 0;
  char num_buffer[20];
  size_t len;
  
  uint64_t sc   =   rdcycle();
  uint64_t si   =   rdinstret();
  uint64_t sa   =   rd_mhpmcounter3();
  uint64_t sm   =   rd_mhpmcounter4();
  uint64_t sl   =   rd_mhpmcounter5();
  uint64_t ss   =   rd_mhpmcounter6();
  uint64_t sb   =   rd_mhpmcounter7();
  uint64_t sbe  =   rd_mhpmcounter8();
  uint64_t sbt  =   rd_mhpmcounter9();
  uint64_t sbnt =   rd_mhpmcounter10();
  uint64_t sbth =   rd_mhpmcounter11();
  uint64_t sbtm =   rd_mhpmcounter12();
  uint64_t sch  =   rd_mhpmcounter13();
  uint64_t sdh  =   rd_mhpmcounter14();
  uint64_t ssh  =   rd_mhpmcounter15();

  conv2d_lu(bias);

  uint64_t ec   =   rdcycle();
  uint64_t ei   =   rdinstret();
  uint64_t ea   =   rd_mhpmcounter3();
  uint64_t em   =   rd_mhpmcounter4();
  uint64_t el   =   rd_mhpmcounter5();
  uint64_t es   =   rd_mhpmcounter6();
  uint64_t eb   =   rd_mhpmcounter7();
  uint64_t ebe  =   rd_mhpmcounter8();
  uint64_t ebt  =   rd_mhpmcounter9();
  uint64_t ebnt =   rd_mhpmcounter10();
  uint64_t ebth =   rd_mhpmcounter11();
  uint64_t ebtm =   rd_mhpmcounter12();
  uint64_t ech  =   rd_mhpmcounter13();
  uint64_t edh  =   rd_mhpmcounter14();
  uint64_t esh  =   rd_mhpmcounter15();

  write(1,"--------------------",20);
  write(1,"\n",1);
  write(1,"Metric start",15);
  write(1,"\n",1);

  write(1, "- Cycles: ", 10);
  len = itoa_custom(num_buffer, (int)(ec - sc));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Control hazard:   ", 20);
  len = itoa_custom(num_buffer, (int)(ech - sch));
  write(1, num_buffer, len);
  write(1,"\n",1);
  
  write(1, "- Data hazard:      ", 20);
  len = itoa_custom(num_buffer, (int)(edh - sdh));
  write(1, num_buffer, len);
  write(1,"\n",1);
  
  write(1, "- Structure hazard: ", 20);
  len = itoa_custom(num_buffer, (int)(esh - ssh));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"\n",1);
  write(1, "- Instruction", 15);
  write(1,"\n",1);
  write(1, "- Total:  ", 10);
  len = itoa_custom(num_buffer, (int)(ei - si));
  write(1, num_buffer, len);

  write(1,"\n",1);
  write(1, "- Add:    ", 10);
  len = itoa_custom(num_buffer, (int)(ea - sa));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Mul:    ", 10);
  len = itoa_custom(num_buffer, (int)(em - sm));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Load:   ", 10);
  len = itoa_custom(num_buffer, (int)(el - sl));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Store:  ", 10);
  len = itoa_custom(num_buffer, (int)(es - ss));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"\n",1);
  write(1, "- Branch Metric", 15);
  write(1,"\n",1);
  write(1, "- Branch:           ", 20);
  len = itoa_custom(num_buffer, (int)(eb - sb));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Branch Hit:       ", 20);
  len = itoa_custom(num_buffer, (int)(eb - sb) - (int)(ebe - sbe));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Branch Miss:      ", 20);
  len = itoa_custom(num_buffer, (int)(ebe - sbe));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Branch Taken:     ", 20);
  len = itoa_custom(num_buffer, (int)(ebt - sbt));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- Branch Not taken: ", 20);
  len = itoa_custom(num_buffer, (int)(ebnt - sbnt));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"\n",1);
  write(1, "- BTB Metric", 15);
  write(1,"\n",1);
  write(1, "- BTB Hit:  ", 15);
  len = itoa_custom(num_buffer, (int)(ebth - sbth));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1, "- BTB Miss: ", 15);
  len = itoa_custom(num_buffer, (int)(ebtm - sbtm));
  write(1, num_buffer, len);
  write(1,"\n",1);

  write(1,"Metric end",10);
  write(1,"\n",1);
  write(1,"--------------------",20);
  write(1,"\n",1);
  return 0;
}